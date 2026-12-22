"""Verify memory, input invariants and reported test scores."""
import json
from pathlib import Path
import numpy as np
from sequence import Memory, ROOT, SEEDS, load, view
from continuation import groups


def literal(inputs, table, rate):
    ids, weight = inputs
    state = np.zeros((len(ids),32))
    keep = np.exp(-np.exp(rate.astype(float)))
    for i in range(32):
        state *= keep
        state += weight[:,i,None]*table[ids[:,i].clip(max=1023)].astype(float)
    return state


def verify():
    sets,idf = load()
    ids,sizes = sets[1]
    result = json.loads(Path('sequence.json').read_text())
    for role,inp in enumerate(view(ids[:16],idf),2):
        agent = Memory(40501,role)
        agent.w['rate'][:] = np.linspace(-5,-1,32)
        state = agent.read(inp,slice(None))
        expected = literal(inp,agent.table(),agent.w['rate'])
        np.testing.assert_allclose(state,expected,atol=1e-6)
        eps = .0001
        rate = agent.w['rate'].astype(float)
        derivative = (literal(inp,agent.table(),rate+eps)-literal(inp,agent.table(),rate-eps))/(2*eps)
        np.testing.assert_allclose(agent.deriv,derivative,atol=1e-6)
    for s,row in zip(SEEDS,result['rows'],strict=True):
        assert s==row['seed']
        for k,(tokens,_) in enumerate(sets):
            for a,b in zip(view(tokens,idf),view(tokens,idf,s,k)):
                np.testing.assert_array_equal(np.sort(a[0]),np.sort(b[0]))
        for name,shuffle in [('ordered',False),('scrambled',True),('test_scramble',True)]:
            arm = 'ordered' if name=='test_scramble' else name
            x,y = view(ids,idf,s if shuffle else None,1)
            with np.load(ROOT/f'{s}-{arm}.npz') as ar:
                packet = literal(x,ar['A'],ar['ra']).reshape(-1,4,8).argmax(2)
                candidates = literal(y,ar['B'].T,ar['rb'])
            rates = []
            offset = 0
            for book,n in enumerate(sizes):
                g = groups(n,book,16).reshape(-1,4)+offset
                scores = sum(candidates[g[:,None,:],8*j+packet[g,j,None]] for j in range(4))
                rates.append(float((scores.argmax(2)==np.arange(4)).mean()))
                offset += n
            # Single precision may break near ties differently.
            assert abs(np.mean(rates)-row[name])<.0001
    print('Passed literal recurrence, derivative, word-count and held-out checks')


if __name__=='__main__':
    verify()
