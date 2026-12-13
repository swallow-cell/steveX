"""Shared JEPA model and feature encoding used by training and serving."""
import copy
import hashlib
import json
import math
import re

import torch
from torch import nn
from torch.nn import functional as F


def stable_bucket(field, width):
    code = int.from_bytes(hashlib.blake2s(field.encode(), digest_size=4).digest(), "little")
    return code % width


VERSION = "stevex-shared-jepa-pilot-v1"
RESIDUAL_VERSION = "stevex-shared-jepa-pilot-v2"
RESOURCE_VERSION = "stevex-shared-jepa-resource-experiment"
COVERAGE_VERSION = "stevex-shared-jepa-coverage-experiment-v2"
COVERAGE_DOMAINS = ("smelt", "escape", "coordination", "long")
CONTROL_CONTEXT = {
    "smelt": {"load": "input_item", "get-input": "input_item", "fuel": "fuel_item",
              "get-fuel": "fuel_item", "take-output": "output_item"},
    "escape": {},
    "coordination": {skill: "transfer_item" for skill in ("request", "pack", "deliver", "receive")},
    "long": {"gather": "material", "craft": "output_item", "build": "output_item"},
}
STATE = 160
TEXT = 256
ACTION = 160
WIDTH = 96


def words(text):
    return re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]", text.lower())


def add(vector, key, value=1.):
    vector[stable_bucket(key, len(vector))] += value


def text_vector(text):
    vector = torch.zeros(TEXT)
    tokens = words(text)
    for token in tokens:
        add(vector,token)
    for pair in zip(tokens,tokens[1:]):
        add(vector," ".join(pair))
    return F.normalize(vector,dim=0)


def state_vector(domain, state):
    vector = torch.zeros(STATE)
    add(vector,"domain:"+domain)
    for key,value in state.items():
        if isinstance(value,str):
            add(vector,key+"="+value)
        elif isinstance(value,(float,int)) and math.isfinite(value):
            add(vector,key,math.copysign(math.log1p(abs(value))/5,value))
    return vector


def action_vector(instruction, state, action):
    vector = torch.zeros(ACTION)
    skill = action["skill"]
    command = action.get("command","")
    verb = command.split()[0] if command else skill
    add(vector,"skill:"+verb)
    item = action.get("item")
    if item:
        add(vector,"item:"+item)
        add(vector,"stock",math.log1p(max(0,state.get("item:"+item,0)))/5)
        add(vector,"queried",state.get("queried:"+item,0))
        if item.lower() in instruction.lower(): add(vector,"item-mentioned")
        if item == state.get("target_item"): add(vector,"blueprint-material-match")
    if action.get("position"):
        coordinates = action["position"]
        if coordinates == [state.get("target_"+axis) for axis in "xyz"]:
            add(vector,"blueprint-position-match")
        for axis,coord in zip("xyz",coordinates):
            add(vector,"pos:"+axis,coord/24)
    for token in words(command):
        add(vector,"command:"+token)
    if action.get("station"): add(vector,"station:"+action["station"])
    if action.get("repetitions"): add(vector,"repetitions",math.log1p(action["repetitions"])/5)
    for index, value in enumerate(action.get("resource_features", [])):
        add(vector, f"resource-action:{index}", value)
    return vector


def model_features(domain, instruction, state, actions):
    """Encode task-control state without relying on literal material, place or teammate names."""
    if domain in CONTROL_CONTEXT:
        bindings = CONTROL_CONTEXT[domain]
        normalized = []
        for action in actions:
            bound = action.copy()
            field = bindings.get(action["skill"])
            if field and action.get("item"):
                bound["item"] = field if action["item"] == state.get(field) else "different-item"
            normalized.append(bound)
        actions = normalized
        state = {key:value for key,value in state.items() if not isinstance(value,str)}
        instruction = domain
    return state_vector(domain,state),text_vector(instruction),torch.stack(
        [action_vector(instruction,state,action) for action in actions])


class SharedJEPA(nn.Module):
    def __init__(self, residual=False):
        super().__init__()
        self.residual = residual
        self.encoder = nn.Sequential(nn.Linear(STATE,WIDTH),nn.LayerNorm(WIDTH),nn.GELU(),nn.Linear(WIDTH,WIDTH))
        self.target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.goal = nn.Sequential(nn.Linear(TEXT,WIDTH),nn.GELU())
        self.action = nn.Sequential(nn.Linear(ACTION,WIDTH),nn.GELU())
        self.predict = nn.Sequential(nn.Linear(3*WIDTH,2*WIDTH),nn.GELU(),nn.Linear(2*WIDTH,WIDTH))
        self.score = nn.Sequential(nn.Linear(4*WIDTH,WIDTH),nn.GELU(),nn.Linear(WIDTH,1))
        self.readout = nn.Linear(WIDTH,STATE)
        if residual:
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)

    def forward(self, before, instruction, actions):
        n = actions.shape[1]
        current = self.encoder(before).unsqueeze(1).expand(-1,n,-1)
        goal = self.goal(instruction).unsqueeze(1).expand(-1,n,-1)
        context = torch.cat([current,goal,self.action(actions)],dim=-1)
        forecast = self.predict(context)
        if self.residual:
            forecast = current + forecast
        score = self.score(torch.cat([context,forecast],dim=-1)).squeeze(-1)
        decoded = self.readout(forecast-current if self.residual else forecast)
        if self.residual:
            decoded = before.unsqueeze(1) + decoded
        return score,forecast,decoded

    @torch.no_grad()
    def update_target(self):
        for frozen,online in zip(self.target.parameters(),self.encoder.parameters()):
            frozen.lerp_(online,.02)

@torch.inference_mode()
def predict(model, request, *, allow_resource=False, allow_coverage=False):
    domain, instruction, state, candidates = (request[key] for key in ("domain","instruction","state","candidates"))
    domains = ("craft", "build", "pillager", "mixed", "resource") if allow_resource else ("craft", "build", "pillager", "mixed")
    if allow_coverage:
        domains += COVERAGE_DOMAINS
    if domain not in domains or not instruction or not 1<=len(candidates)<=64:
        raise ValueError("Invalid observation or candidate limit")
    ids = [json.dumps(a,sort_keys=True,ensure_ascii=False) for a in candidates]
    if len(ids)!=len(set(ids)):
        raise ValueError("Duplicate action")
    observed, goal, actions = model_features(domain,instruction,state,candidates)
    scores,latents,_ = model(observed[None],goal[None],actions[None])
    return {"predictions":[{"id":hashlib.sha256(ids[i].encode()).hexdigest(),"action":candidates[i],
                            "score":float(scores[0,i]),"latent":latents[0,i].tolist()}
                           for i in scores[0].argsort(descending=True).tolist()]}
