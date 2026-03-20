import pandas as pd
import spacy
from spacy.lang.en.stop_words import STOP_WORDS
from gensim.models import Phrases
from gensim.models.phrases import Phraser
import gensim.corpora as corpora
from gensim.models import CoherenceModel
import matplotlib.pyplot as plt
import tomotopy as tp
import os
import pickle
from tqdm import tqdm

# --------------------------
# 第一步：深度自然语言预处理
# --------------------------
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

academic_stopwords = {"paper", "study", "section", "table", "conclusion", "literature", "model", "data", "result", "estimate", "test", "hypothesis"}
all_stopwords = STOP_WORDS.union(academic_stopwords)

def preprocess_text(text):
    doc = nlp(text)
    processed_tokens = []
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space or token.text.lower() in all_stopwords:
            continue
        if token.pos_ in ["NOUN", "PROPN", "ADJ"]:
            processed_tokens.append(token.lemma_.lower())
    return processed_tokens

def save_pickle(data, filepath):
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
        
def load_pickle(filepath):
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def main():
    # 利用缓存续跑机制加载或处理数据
    if os.path.exists("ngram_docs.pkl"):
        print("检测到本地已有 ngram_docs.pkl，直接加载缓存以续跑...")
        ngram_docs = load_pickle("ngram_docs.pkl")
    else:
        if os.path.exists("processed_docs.pkl"):
            print("检测到本地已有 processed_docs.pkl，直接加载缓存以续跑...")
            processed_docs = load_pickle("processed_docs.pkl")
        else:
            print("加载数据...")
            df = pd.read_excel("Econometric_methodology.xlsx")
            text_data = df['abstract'].dropna().astype(str).tolist()
            
            print("进行深度 NLP 预处理 (词性过滤、词形还原)...")
            processed_docs = []
            # 加入 tqdm 进度条
            for doc in tqdm(text_data, desc="预处理文本"):
                processed_docs.append(preprocess_text(doc))
                
            print("保存 processed_docs.pkl...")
            save_pickle(processed_docs, "processed_docs.pkl")

        print("基于互信息构建短语 (N-gram Collocation Detection)...")
        bigram_phrases = Phrases(processed_docs, min_count=5, threshold=10)
        trigram_phrases = Phrases(bigram_phrases[processed_docs], threshold=10)
        bigram_model = Phraser(bigram_phrases)
        trigram_model = Phraser(trigram_phrases)

        ngram_docs = []
        # 加入 tqdm 进度条
        for doc in tqdm(processed_docs, desc="合并 N-grams 短语"):
            ngram_docs.append(trigram_model[bigram_model[doc]])
            
        print("保存 ngram_docs.pkl...")
        save_pickle(ngram_docs, "ngram_docs.pkl")

    # --------------------------
    # 第二步：极致的词典修剪
    # --------------------------
    if os.path.exists("id2word.pkl"):
        print("检测到本地已有 id2word.pkl，直接加载缓存以续跑...")
        id2word = load_pickle("id2word.pkl")
    else:
        print("构建并修剪词典...")
        id2word = corpora.Dictionary(ngram_docs)
        id2word.filter_extremes(no_below=5, no_above=0.3)
        save_pickle(id2word, "id2word.pkl")

    # --------------------------
    # 第三步 & 第四步：核心算法与网格搜索 (带步步保存进度)
    # --------------------------
    start_k, limit_k, step_k = 5, 35, 5

    # 从本地加载过往运行好的所有模型得分，实现断点续传
    if os.path.exists("coherence_results.pkl"):
        print("检测到历史训练的 coherence_results.pkl，直接加载以续跑...")
        coherence_results = load_pickle("coherence_results.pkl")
    else:
        coherence_results = {}

    print("开始超参数网格搜索...")
    valid_words = set(id2word.token2id.keys())
    os.makedirs("models", exist_ok=True)

    for num_topics in range(start_k, limit_k, step_k):
        if num_topics in coherence_results:
            print(f"主题数 K={num_topics} 已经计算过，C_V 得分={coherence_results[num_topics]:.4f}，直接跳过并复用...")
            continue
            
        print(f"\n正在训练包含 {num_topics} 个主题的模型...")
        
        mdl = tp.LDAModel(k=num_topics, rm_top=0)
        mdl.optim_interval = 10
        
        # 加入 tqdm 进度条
        for doc in tqdm(ngram_docs, desc=f"为 K={num_topics} 加载文档"):
            filtered_doc = [word for word in doc if word in valid_words]
            if filtered_doc:
                mdl.add_doc(filtered_doc)
                
        print("进入 Gibbs Sampling (预热篇)...")
        mdl.train(0)
        mdl.burn_in = 100
        
        print("执行大规模并行 Gibbs 训练...")
        # 使用 tqdm 追踪循环迭代的过程
        with tqdm(total=1000, desc=f"训练 K={num_topics} 模型") as pbar:
            for i in range(0, 1000, 10):
                mdl.train(10, workers=4)
                pbar.update(10)
                
        # 每跑完一个 K，就保存对应的那个物理模型（支持随时 load 回来分析）
        model_path = f"models/tomotopy_k{num_topics}.bin"
        mdl.save(model_path, full=True)
        
        topics = []
        for k in range(mdl.k):
            topic_words = [word for word, prob in mdl.get_topic_words(k, top_n=20)]
            topics.append(topic_words)
            
        coherencemodel = CoherenceModel(
            topics=topics, 
            texts=ngram_docs, 
            dictionary=id2word, 
            coherence='c_v'
        )
        score = coherencemodel.get_coherence()
        coherence_results[num_topics] = score
        print(f"保存主题数 K={num_topics}，Coherence Score={score:.4f}")
        
        # 断点保存，每次循环做完就将当下的字典覆写过去，防止中断
        save_pickle(coherence_results, "coherence_results.pkl")

    # 当所有的 K 都训练完成，提取列表供画图
    coherence_scores = [coherence_results[k] for k in range(start_k, limit_k, step_k)]

    best_index = coherence_scores.index(max(coherence_scores))
    optimal_k = start_k + best_index * step_k

    print(f"\n最佳主题数 (K): {optimal_k}，最高 C_V 得分: {coherence_scores[best_index]:.4f}")

    # 画图并保存
    x = range(start_k, limit_k, step_k)
    plt.figure(figsize=(10, 6))
    plt.plot(x, coherence_scores, marker='o', linestyle='-', color='b')
    plt.title("Coherence Score C_V vs. K")
    plt.xlabel("K")
    plt.ylabel("C_V")
    plt.grid(True)
    plt.savefig("cv_scores_plot.png")
    # plt.show() 放在最后以免阻塞
    
    # --------------------------
    # 第五步：展示每一个话题的 Anchor Words
    # --------------------------
    print(f"\n==========================================")
    print(f"正在分析并展示最佳模型 (K={optimal_k}) 的各个话题代表词...")
    print(f"==========================================")
    
    best_model_path = f"models/tomotopy_k{optimal_k}.bin"
    # 加载已缓存的最佳物理模型
    best_mdl = tp.LDAModel.load(best_model_path)
    
    topic_results = []
    # 遍历每个主题 k
    for k in range(best_mdl.k):
        # 提取前 15 个最核心的 Anchor Words
        anchor_words = [word for word, prob in best_mdl.get_topic_words(k, top_n=15)]
        topic_desc = ", ".join(anchor_words)
        print(f"Topic #{k+1}: {topic_desc}")
        topic_results.append({
            "Topic ID": k+1,
            "Anchor Words (Top 15)": topic_desc
        })
        
    # 直接将结果保存成表格，极大地贴近发论文时的需求
    topic_df = pd.DataFrame(topic_results)
    topic_file = f"Optimal_Topics_K{optimal_k}.xlsx"
    topic_df.to_excel(topic_file, index=False)
    print(f"\n✅ 话题及前15个代表词已成功保存至本地表格: {topic_file}")
    
    plt.show()

if __name__ == '__main__':
    # 这一行至关重要：在 Windows 上运行使用了 multiprocessing（如 CoherenceModel 测试模块）的多进程代码时，
    # 必须把主要执行流程防在 if __name__ == "__main__": 下，否则会激起无限循环重启。
    # 如果打成独立可运行的 EXE 可能还要加一句 `multiprocessing.freeze_support()`，但正常跑脚本有这句即可。
    from multiprocessing import freeze_support
    freeze_support()
    main()
