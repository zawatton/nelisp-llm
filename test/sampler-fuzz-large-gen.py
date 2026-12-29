#!/usr/bin/env python3
# Broad parameter-shape generator at production-scale vocabulary sizes.
import random,sys
r=random.Random(int(sys.argv[1])); n=int(sys.argv[2])
names=["penalties","dry","top_n_sigma","top_k","typ_p","top_p","min_p","xtc","temperature"]
for i in range(n):
    c=r.random; kind="mix" if c()<.7 else r.choice(["miro1","miro2","adapt"])
    s=names[:] if c()<.5 else r.sample(names,r.randint(1,9))
    on=lambda p:c()<p
    v=r.choice([5000,8192,12000,20000])
    f=[i,kind,",".join(s),v,r.choice([256,1024,2048,40]),r.randrange(1,2**31),r.choice([0,1,7,r.randrange(2**32-1)]),
       r.choice([0,1,2,5,40,1000]),r.choice([0,0.1,0.5,0.9,0.95,1.0]),r.choice([0,0.02,0.05,0.3,1.0]),r.choice([1.0,1.0,0.2,0.7,0.95]),
       r.choice([0,0.1,0.7,0.8,1.0,1.5,-1]),r.choice([0,0,0.5,1.2]),r.choice([1.0,0.5,2.0]),
       r.choice([0,3,64]),r.choice([1.0,1.1,1.5,0.8]),r.choice([0,0.3,-0.2]),r.choice([0,0.4,-0.5]),
       r.choice([0,0,1,3]),r.choice([-1,-1,0.5,1.5,3]),r.choice([0,0,0.5,1]),r.choice([0.05,0.1,0.3,0.6]),
       r.choice([0,0,0.8,1.5]),r.choice([1.75,1.2,1.0,0.5]),r.choice([0,1,2,3]),r.choice([0,5,64]),r.choice([1,3,5,8]),r.choice([0.1,0.5,1]),
       r.choice([0.1,0.5,0.9]),r.choice([0,0.5,0.9,0.99]),
       ",".join("%d:%s"%(r.randrange(v),r.choice([1.5,-2,-100])) for _ in range(r.choice([0,0,1,4]))) or "-",
       r.choice([3,8,20])]
    print("\t".join(map(str,f)))
