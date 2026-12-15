"""Network only for additional snapshots. The packaged replay is fully offline."""
import json
from fetch import P, acquire, CONFIG

c=json.loads((P/'protocol.json').read_text())['new_group_C']
b=sum(json.loads((P/'replication_design.json').read_text())['pairs'],[])
if __name__=='__main__':
    for code in c:
        acquire(code,CONFIG['start'],CONFIG['end'])
    for code in b+c:
        acquire(code,CONFIG['start'],CONFIG['end'],tag='unadjusted_'+code,adjusted=0)
