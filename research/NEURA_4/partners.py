from spontaneous import ROOT,load,N
import numpy as np
import json
rows={}
for folder in sorted(ROOT.iterdir()):
    l=load(folder/'logs.npz')['free']
    counts=np.array([np.bincount(a[a[:,6]==1,4],minlength=N) for a in l.transpose(1,0,2)])
    top=counts.argmax(1)
    rows[folder.name]=dict(counts=counts.tolist(),preferred=top.tolist(),distinct=len(set(top)),
        mean_share=float((counts.max(1)/counts.sum(1)).mean()))
    print(folder.name,len(set(top)),rows[folder.name]['mean_share'],top)
print('Rows are senders, columns are recipients.')
PathOut=ROOT.parent/'partners.json'
PathOut.write_text(json.dumps(rows,indent=2)+'\n')
