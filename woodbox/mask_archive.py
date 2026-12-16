"""Lossless SAM observations for replay, including suppressed candidates."""
import os
from pathlib import Path
import numpy as np


def write_pack(path, shape, ids, scores, masks):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    bits=np.asarray([np.packbits(m) for m in masks],dtype=np.uint8).reshape(len(ids),(int(np.prod(shape))+7)//8)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,shape=shape,ids=np.asarray(ids,int),scores=np.asarray(scores,float),bits=bits)
    os.replace(tmp,path)


def save_raw(path,raw,shape):
    write_pack(path,shape,list(range(1,len(raw)+1)),[r[1] for r in raw],[r[3] for r in raw])


def load_raw(path,shape):
    import cv2
    with np.load(path,allow_pickle=False) as z:
        ids,scores,bits=z['ids'],z['scores'],z['bits']
        if tuple(z['shape'])!=tuple(shape) or not np.array_equal(ids,np.arange(1,len(bits)+1)) or len(scores)!=len(bits):
            raise ValueError('Inconsistent SAM3 observation archive')
    masks=np.unpackbits(bits,axis=1,count=int(np.prod(shape))).reshape((len(ids),*shape))
    raw=[]
    for m,s in zip(masks,scores):
        x,y,w,h=cv2.boundingRect(m)
        raw.append(([x,y,x+w,y+h],float(s),'wooden crate',m.view(bool),None))
    return raw
