import tomotopy as tp
import json
with open('tomotopy_methods.json', 'w') as f:
    json.dump(dir(tp.LDAModel), f)
