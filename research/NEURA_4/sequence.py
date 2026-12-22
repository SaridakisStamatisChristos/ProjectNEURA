"""Learned diagonal recurrent memory for the NEURA continuation task."""
import json
from pathlib import Path
import re
import sys
import numpy as np
from continuation import BOOKS, SEEDS, Policy, accuracy, batches, features, rng, save

ROOT = Path('sequence_data')
LAG = np.arange(31, -1, -1, dtype='f')[:, None]


def prepare(folder):
    with np.load('continuation_data/counts.npz') as data:
        vocab = {w:i for i,w in enumerate(data['vocab'])}
        sizes = data['sizes']
        parts = [[], []]
        for j,book in enumerate(BOOKS):
            raw = (folder/f'{book}.txt').read_text()
            body = raw.split('*** START')[1].split('*** END')[0]
            words = re.findall('[A-Za-z]+', body)[1000:-200]
            cut = len(words)*3//4
            for k, pool in enumerate((words[:cut], words[cut:])):
                parts[k].extend(vocab.get(w.lower(),1024) for w in pool[:64*sizes[k,j]])
        out = dict(sizes=sizes)
        for key, part in zip(('train','test'), parts):
            ids = np.array(part, dtype='u2').reshape(-1,2,32)
            counts = np.zeros((2*len(ids),1025),'u1')
            np.add.at(counts,(np.arange(len(counts))[:,None], ids.reshape(-1,32)),1)
            assert np.array_equal(counts[:,:1024],data[key].reshape(-1,1024))
            out[key] = ids
        save(ROOT/'tokens.npz',out)


def load():
    with np.load(ROOT/'tokens.npz') as data:
        train = data['train'].reshape(-1,32)
        present = np.zeros((len(train),1025),bool)
        present[np.arange(len(train))[:,None],train] = True
        idf = (1+np.log((1+len(train))/(1+present.sum(0)))).astype('f')
        idf[-1] = 0
        return [(data[k],sizes) for k,sizes in zip(('train','test'),data['sizes'])],idf


def view(ids, idf, seed=None, split=0):
    if seed is not None:
        ids = rng(seed,80+split).permuted(ids,axis=2)
    result = []
    for tokens in (ids[:,0],ids[:,1,::-1]):
        counts = np.zeros((len(ids),1025),'f')
        np.add.at(counts,(np.arange(len(ids))[:,None],tokens),1)
        norm = np.linalg.norm(counts*idf,axis=1,keepdims=True)
        assert norm.min()>0
        result.append((tokens,2*idf[tokens]/norm))
    return result


class Memory(Policy):
    def __init__(self, seed, role):
        super().__init__([seed,role],dict(W=(1024,32) if role==2 else (32,1024), rate=(32,)))
        self.w['rate'].fill(-3.5)
        self.sender = role==2

    def table(self):
        return self.w['W'] if self.sender else self.w['W'].T

    def read(self, inputs, idx):
        # Closed form of h[t] = exp(-exp(rate))*h[t-1] + weight[t]*embedding[t].
        tokens, weights = (v[idx] for v in inputs)
        power = -LAG*np.exp(self.w['rate'])
        self.coeff = weights[:,:,None]*np.exp(power)
        self.tokens = tokens
        terms = self.table()[tokens.clip(max=1023)]*self.coeff
        self.deriv = (terms*power).sum(1)
        return terms.sum(1)

    def learn(self, grad, reward):
        values = self.coeff*grad[:,None,:]
        bins = self.tokens[:,:,None].astype('i')*32+np.arange(32,dtype='i')
        dw = np.bincount(bins.ravel(), values.ravel(), minlength=1025*32)
        dw = dw.reshape(1025,32)[:-1].astype('f')
        self.update(dict(W=dw if self.sender else dw.T,
                         rate=(self.deriv*grad).sum(0)),reward,.04)
        np.clip(self.w['rate'],-10,1,out=self.w['rate'])


def train(s, name, views, sizes):
    a,b = Memory(s,2),Memory(s,3)
    log = []
    for group in batches(s,sizes):
        idx = group.ravel()
        z = a.read(views[0],idx).reshape(-1,8)
        p = np.exp(z-z.max(1,keepdims=True))
        p /= p.sum(1,keepdims=True)
        m = (p.astype(float).cumsum(1)<a.r.random((len(p),1))).sum(1).clip(max=7)
        p[np.arange(len(m)),m] -= 1
        m = m.reshape(-1,4)
        f = features(m).reshape(8,4,32)
        y = b.read(views[1],idx).reshape(8,4,32)
        choice, grad = b.draw((f @ y.transpose(0,2,1)).reshape(32,4))
        reward = (choice==np.arange(32)%4).astype('f')
        advantage = (reward[:,None]-a.base)/32
        a.learn(-p.reshape(32,32)*advantage,reward)
        dy = (grad*advantage).reshape(8,4,4).transpose(0,2,1) @ f
        b.learn(dy.reshape(32,32),reward)
        log.append(np.column_stack((idx,m,choice,reward)).astype('u2'))
    save(ROOT/f'{s}-{name}.npz',dict(A=a.w['W'],B=b.w['W'],ra=a.w['rate'],
                                    rb=b.w['rate'],log=np.vstack(log)))


def score(a,b,views,sizes):
    def encode(agent,v):
        return np.vstack([agent.read(v,slice(i,i+256)) for i in range(0,len(v[0]),256)])
    m = encode(a,views[0]).reshape(-1,4,8).argmax(2)
    return accuracy(features(m),encode(b,views[1]),sizes,16)


def run(s, sets, idf, replay):
    (train_ids,train_sizes),(test_ids,sizes) = sets
    original = view(test_ids,idf)
    scrambled = view(test_ids,idf,s,1)
    row = dict(seed=s)
    for name,seed,test in [('ordered',None,original),('scrambled',s,scrambled)]:
        if not replay:
            train(s,name,view(train_ids,idf,seed),train_sizes)
        a,b = Memory(s,2),Memory(s,3)
        with np.load(ROOT/f'{s}-{name}.npz') as ar:
            log = ar['log']
            assert np.array_equal(log[:,0],batches(s,train_sizes).ravel())
            assert np.array_equal(log[:,6],log[:,5]==np.arange(len(log))%4)
            assert log[:,1:5].max()<8 and log[:,5].max()<4
            for agent,w,r in [(a,'A','ra'),(b,'B','rb')]:
                agent.w.update(W=ar[w],rate=ar[r])
                assert np.isfinite(ar[w]).all() and np.isfinite(ar[r]).all()
        row[name+'_books'] = score(a,b,test,sizes)
        row[name] = float(np.mean(row[name+'_books']))
        if seed is None:
            row['test_scramble'] = float(np.mean(score(a,b,scrambled,sizes)))
    return row


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    if '--prepare' in sys.argv:
        prepare(Path(sys.argv[sys.argv.index('--prepare')+1]))
    sets,idf = load()
    rows = []
    for s in SEEDS:
        row = run(s,sets,idf,'--replay' in sys.argv)
        rows.append(row)
        print(s,row['ordered'],row['scrambled'],row['test_scramble'],flush=True)
    base = json.loads(Path('continuation.json').read_text())['rows']
    assert [r['seed'] for r in base]==list(SEEDS)
    values = {k:np.array([r[k] for r in rows]) for k in ('ordered','scrambled','test_scramble')}
    values['counts'] = np.array([r['test'] for r in base])
    ix = rng(40500,100).integers(10,size=(20000,10))
    summary = {k:float(v.mean()) for k,v in values.items()}
    for k in ('scrambled','test_scramble','counts'):
        diff = values['ordered']-values[k]
        summary['vs_'+k] = dict(gain=float(diff.mean()),wins=int((diff>0).sum()),
            ci=np.quantile(diff[ix].mean(1),[.025,.975]).tolist())
    print(summary)
    path = Path('sequence.json')
    content = json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n'
    if path.exists():
        assert path.read_text()==content
    else:
        path.write_text(content)
