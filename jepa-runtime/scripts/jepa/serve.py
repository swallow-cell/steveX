"""Serve the frozen resource-v2 JEPA checkpoint."""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn
from resource_pool_service import pool_operation

torch.set_num_threads(2)

class Model(nn.Module):
    def __init__(self, width, method):
        super().__init__()
        self.method=method
        self.encoder=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,64))
        self.target=copy.deepcopy(self.encoder).requires_grad_(False)
        self.predictor=nn.Sequential(nn.Linear(78,128),nn.SiLU(),nn.Linear(128,64))
        self.policy=nn.Sequential(nn.Linear(78,64),nn.SiLU(),nn.Linear(64,1))
        self.readout=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,2))
        self.direct=nn.Sequential(nn.Linear(78,128),nn.SiLU(),nn.Linear(128,2))
    def forecast(self,z,a):
        za=torch.cat([z,a],-1)
        if self.method=='direct':return self.direct(za),None
        predicted=self.predictor(za)
        return self.readout(torch.cat([z,predicted],-1)),predicted
    def scores(self,x,actions):
        z=self.encoder(x).expand(len(actions),-1)
        policy=self.policy(torch.cat([z,actions],-1)).squeeze(-1)
        if self.method=='bc':return policy,torch.zeros_like(policy),None
        outcome,_=self.forecast(z,actions)
        # Fixed, validation-independent scale: resource gain valued at 30 s;
        # exploration may still be proposed by the imitation policy.
        utility=3*outcome[:,0].sigmoid()-2*outcome[:,1].sigmoid()
        return policy,utility,outcome
    def ema(self):
        with torch.no_grad():
            for t,s in zip(self.target.parameters(),self.encoder.parameters()):t.lerp_(s,.01)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    filename = Path(args.checkpoint)
    ckpt = torch.load(filename, map_location="cpu", weights_only=True)
    if ckpt["schema"] != "resource-v2" or ckpt["method"] != "jepa":
        raise ValueError("Expected resource-v2 JEPA checkpoint")
    model = Model(ckpt["width"], ckpt["method"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    version = hashlib.sha256(filename.read_bytes()).hexdigest()
    print(json.dumps({"ready":True}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            reply = pool_operation(model, request, ckpt.get("temperature", 1.), "jepa", version)
        except (ValueError, TypeError, RuntimeError, KeyError) as error:
            reply = {"error":str(error)}
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
