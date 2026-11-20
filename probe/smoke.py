import json,subprocess,sys
p,m=sys.argv[1:3]
base=dict(id="start",stacks_bb=[100]*8,hero=4,hole=["As","Ad"],board=[],actions=[])
badrows=[dict(base,hero=0),dict(base,actions=[2.5]),dict(base,hole=["As","As"]),dict(base,actions=["check"])]
rows=[base,dict(base,hole=["7c","2d"]),*badrows]
r=subprocess.run([p,m],input=''.join(json.dumps(x)+'\n' for x in rows),text=True,capture_output=True,check=True)
out=[json.loads(x) for x in r.stdout.splitlines()]
assert [x['action'] for x in out[:2]]==['raise','fold'],out[:2]
assert out[0]['raise_to_bb']==5 and out[0]['cost_bb']==2 and out[0]['pot_bb']==3.5
assert out[0]['details']['menu']==['fold','call',800,1000,None]
assert all('error' in x for x in out[2:])
print("6 replay and input checks passed")
