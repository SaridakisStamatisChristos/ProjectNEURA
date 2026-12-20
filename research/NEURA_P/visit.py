"""Frozen visitor and adaptive host. No shared convention table."""
import random,multiprocessing as mp

def visitor(conn,alphabet):
    # Queued single synchronous requests, fixed one-byte representation.
    while True:
        i=conn.recv_bytes(1)[0]
        if i==255:break
        conn.send_bytes(bytes([alphabet[i]]))

def learner(conn,home,mode):
    choices=[[home.index(m)]+[i for i in range(4) if home[i]!=m] for m in range(4)]
    while True:
        m=conn.recv_bytes(1)[0]
        if m==255:break
        assert m<4
        conn.send_bytes(bytes([choices[m][0]]))
        feedback=conn.recv_bytes(2)
        if feedback==b'':continue
        if mode=='strict':
            assert feedback in (b'\0',b'\1')
            if not feedback[0]:choices[m].pop(0)
        if mode=='paired':choices[m]=[home.index(feedback[1])]
        if mode=='supervised':choices[m]=[feedback[1]]

def receive(c):
    if not c.poll(15):raise TimeoutError('protocol timeout')
    return c.recv_bytes(1)[0]

def execute(seed):
    ctx=mp.get_context('spawn')
    home=random.Random(seed+900).sample(range(4),4)
    r=random.Random(seed+1800)
    guest=r.sample(range(4),4)
    while guest==home:guest=r.sample(range(4),4)
    orders=[r.sample(range(4),4) for _ in range(4)]
    result=dict(home=home,guest=guest,orders=orders,modes={})
    for mode in ('strict','frozen','paired','supervised'):
        a,aa=ctx.Pipe()
        b,bb=ctx.Pipe()
        workers=[ctx.Process(target=visitor,args=(aa,guest)),ctx.Process(target=learner,args=(bb,home,mode))]
        for w in workers:w.start()
        aa.close()
        bb.close()
        log=[]
        def play(i,kind):
            if kind=='return':m=home[i]
            else:
                a.send_bytes(bytes([i]))
                m=receive(a)
            assert m<4
            b.send_bytes(bytes([m]))
            y=receive(b)
            assert y<4
            f=[]
            if kind=='train':
                f=[int(i==y)]
                if mode=='supervised':f.append(i)
                if mode=='paired':f.append(home[i])
            b.send_bytes(bytes(f))
            log.append([kind,i,m,y,f])
        try:
            for order in orders:
                for i in order:play(i,'train')
                for i in range(4):play(i,'test')
            for i in range(4):play(i,'return')
            for c in (a,b):c.send_bytes(bytes([255]))
            for w in workers:
                w.join(15)
                assert w.exitcode==0
        finally:
            for w in workers:
                if w.is_alive():w.terminate()
                w.join()
            a.close()
            b.close()
        result['modes'][mode]=log
    result['restored']=[home.index(home[i]) for i in range(4)]
    return result
