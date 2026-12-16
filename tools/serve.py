"""Start the bundled V60 workbench on a loopback port only."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'woodbox_ui'))
from server import app
from flask import request, jsonify

@app.before_request
def require_model_for_inference():
    if request.method=='POST' and request.path.startswith('/api/start/') and not (ROOT/'models/sam3.pt').is_file():
        return jsonify(error='此副本还没有 SAM3 权重。请先按手册安装 GPU 环境和 models/sam3.pt。'),409

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8737)
    opts=parser.parse_args()
    if not 1 <= opts.port <= 65535:
        parser.error('端口范围为 1 到 65535')
    app.run(host='127.0.0.1',port=opts.port,threaded=True,debug=False,use_reloader=False)

if __name__=='__main__':
    main()
