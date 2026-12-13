"""Language-conditioned action policy and action-conditioned latent forecast."""

import copy
from collections import Counter
import hashlib
import math
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

SKILLS = ("inventory", "recipes", "craft", "DONE", "BLOCKED")
STATIONS = ("hand", "table")
MAX_REPETITIONS = 64
STATE_WIDTH = 128


def action_key(action):
    return (action["skill"], action.get("item"), action.get("recipeId"), action.get("version"),
            action.get("repetitions"), action.get("station"))


def scale(number):
    return math.log1p(max(0, number or 0)) / 6


class Features:
    def __init__(self, catalog, encoder, device, localized_names=None):
        self.catalog = catalog
        self.names = [item["name"] for item in catalog["items"]]
        self.ids = {name: index + 1 for index, name in enumerate(self.names)}
        self.encoder = encoder
        self.device = device
        self.localized_names = localized_names or {}
        version = f"Minecraft {catalog['gameVersion']} data {catalog['dataVersion']}"
        descriptions = []
        self.alias_ids = {}
        for item in catalog["items"]:
            name = item["name"]
            translated = self.localized_names.get(name)
            description = f"{version}: {name} ({item['displayName']})"
            descriptions.append(f"{description} {translated}" if translated else description)
            if not self.localized_names:
                continue
            for alias in {name,translated} - {None}:
                self.alias_ids.setdefault(alias.casefold(), []).append(self.ids[name]-1)
        aliases = []
        for alias in sorted(self.alias_ids, key=lambda term: (-len(term),term)):
            pattern = re.escape(alias)
            aliases.append(rf"(?<![a-z0-9_]){pattern}(?![a-z0-9_])" if alias.isascii() else pattern)
        self.mention_pattern = re.compile("|".join(aliases)) if aliases else None
        vectors = encoder.means(descriptions, device)
        self.items = torch.cat((vectors.new_zeros((1, vectors.shape[1])), vectors), dim=0)

    def catalog_mentions(self, instructions, states):
        if self.mention_pattern is None:
            return None
        scores = torch.zeros(len(states),len(self.names),2)
        for row, (instruction,state) in enumerate(zip(instructions,states)):
            for match in self.mention_pattern.finditer(instruction.casefold()):
                scores[row,self.alias_ids[match[0]],0] = 1
            looked_up = [self.ids[q["item"]]-1 for q in state["queries"] if q["item"] in self.ids]
            scores[row,looked_up,1] = scores[row,looked_up,0]
        return scores.to(self.device)

    def missing_recipe_ingredients(self, states):
        scores = torch.zeros(len(states),len(self.names))
        for row,state in enumerate(states):
            if state["inventory"] is None:
                continue
            inventory = Counter()
            for slot in state["inventory"]:
                inventory[slot["name"]] += slot["count"]
            queried = {q["item"] for q in state["queries"]}
            missing = set()
            for query in state["queries"]:
                for recipe in query["recipes"]:
                    if recipe["supportedByCraft"] and (state["workbench"] is not False or not recipe["requiresWorkbench"]):
                        missing.update(part["item"] for part in recipe["ingredients"]
                                       if part["count"] > inventory[part["item"]])
            indexes = [self.ids[item]-1 for item in missing-queried if item in self.ids]
            scores[row,indexes] = 1
        return scores.to(self.device)

    def state(self, inputs):
        item_rows, kind_rows, value_rows, materials_rows, positions_rows, targets, known_rows = [], [], [], [], [], [], []
        for state in inputs:
            items, kinds, values, ingredients, recipe_positions = [], [], [], [], []

            def add(kind, item=None, values_=(), ingredients_=()):
                items.append(self.ids.get(item, 0))
                kinds.append(kind)
                values.append([*values_, *([0.] * (8 - len(values_)))])
                ingredients.append(list(ingredients_))

            add(0, values_=(state["inventory"] is not None, state["initialInventory"] is not None,
                            state["workbench"] is not None, state["workbench"] is True))
            target = [0.] * len(self.names)
            for kind, inventory in enumerate((state["inventory"], state["initialInventory"]), 1):
                counts = {}
                for slot in inventory or []:
                    counts[slot["name"]] = counts.get(slot["name"], 0) + slot["count"]
                for item, count in counts.items():
                    add(kind, item, (scale(count),))
                    if kind == 1 and item in self.ids:
                        target[self.ids[item] - 1] = count
            for query in state["queries"]:
                add(3, query["item"], (scale(len(query["recipes"])), query["source"] == "availableRecipes"))
                for recipe in query["recipes"]:
                    recipe_positions.append(((query["item"], recipe["index"], query["version"]), len(items)))
                    add(4, query["item"], (scale(recipe["outputCount"]), recipe["requiresWorkbench"],
                                           recipe["supportedByCraft"], scale(recipe["index"])),
                        ((self.ids.get(entry["item"], 0), scale(entry["count"]) * sign)
                         for sign, entries in ((1, recipe["ingredients"]), (-1, recipe["returns"] or []))
                         for entry in entries))
            for step, result in enumerate(state["history"][-8:]):
                error = result["errorCode"] or ""
                error_feature = int.from_bytes(hashlib.sha256(error.encode()).digest()[:2], "little") / 65535 if error else 0
                add(5, result["item"], (SKILLS.index(result["skill"]) / 4, result["ok"], error_feature,
                                        scale(result["completedExecutions"]), scale(result["producedCount"]), step / 8))
            item_rows.append(torch.tensor(items))
            kind_rows.append(torch.tensor(kinds))
            value_rows.append(torch.tensor(values, dtype=torch.float32))
            positions_rows.append(dict(recipe_positions))
            materials_rows.append(ingredients)
            targets.append(target)
            known_rows.append(state["inventory"] is not None)
        width = max(len(items) for items in item_rows)
        kinds = pad_sequence(kind_rows, batch_first=True, padding_value=-1).to(self.device)
        ids = pad_sequence(item_rows, batch_first=True).to(self.device)
        values = pad_sequence(value_rows, batch_first=True).to(self.device)
        locations, material_ids, weights = [], [], []
        for batch, row in enumerate(materials_rows):
            for position, entries in enumerate(row):
                for item, weight in entries:
                    locations.append(batch * width + position)
                    material_ids.append(item)
                    weights.append(weight)
        materials = self.items.new_zeros((len(inputs) * width, self.items.shape[1]))
        if locations:
            indices = torch.tensor(locations, device=self.device)
            material_items = self.items[torch.tensor(material_ids, device=self.device)]
            materials.index_add_(0, indices, material_items * self.items.new_tensor(weights)[:, None])
        return dict(items=self.items[ids], materials=materials.reshape(*ids.shape, -1), kinds=kinds, values=values,
                    positions=positions_rows, counts=torch.tensor(targets, device=self.device),
                    known=torch.tensor(known_rows, device=self.device, dtype=torch.bool))


class StateEncoder(nn.Module):
    def __init__(self, text_width, width):
        super().__init__()
        self.types = nn.Embedding(6, width)
        self.names = nn.Linear(text_width, width, bias=False)
        self.materials = nn.Linear(text_width, width, bias=False)
        self.numeric = nn.Linear(8, width)
        layer = nn.TransformerEncoderLayer(width, 4, 4 * width, batch_first=True, norm_first=True, dropout=0)
        self.layers = nn.TransformerEncoder(layer, 2, nn.LayerNorm(width), enable_nested_tensor=False)

    def forward(self, features):
        kinds = features["kinds"]
        hidden = (self.types(kinds.clamp_min(0)) + self.names(features["items"]) +
                  self.materials(features["materials"]) + self.numeric(features["values"]))
        return self.layers(hidden, src_key_padding_mask=kinds < 0)


class LanguagePolicy(nn.Module):
    def __init__(self, text_width, item_count, width=STATE_WIDTH, localized=False, world_model="dense"):
        super().__init__()
        self.state_encoder = StateEncoder(text_width, width)
        self.target_encoder = copy.deepcopy(self.state_encoder).requires_grad_(False)
        self.text = nn.Linear(text_width, width)
        self.text_positions = nn.Embedding(256, width)
        self.cross = nn.ModuleList(nn.MultiheadAttention(width, 4, batch_first=True) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in self.cross)
        self.skill = nn.Linear(width, len(SKILLS))
        self.objects = nn.Linear(text_width, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.mention_weights = nn.Parameter(torch.tensor([4.,-4.])) if localized else None
        self.craft = nn.Linear(width, width, bias=False)
        self.parameters_head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 66))
        self.action_skill = nn.Embedding(len(SKILLS), width)
        self.action_values = nn.Linear(3, width)
        self.predictor = nn.Sequential(nn.Linear(width * 3, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.readout = nn.Linear(width, item_count)
        self.known_readout = nn.Linear(width, 1)
        if world_model != "dense":
            raise ValueError(f"Unknown JEPA world model: {world_model}")

    def policy(self, state, text, text_mask):
        latent = self.state_encoder(state)
        conditioned = latent
        words = self.text(text) + self.text_positions(torch.arange(text.shape[1], device=text.device))
        for cross, norm in zip(self.cross, self.norm):
            attended, _ = cross(conditioned, words, words, key_padding_mask=~text_mask, need_weights=False)
            conditioned = norm(conditioned + attended)
        return latent, conditioned

    def item_distributions(self, conditioned, features, name_vectors):
        summaries = conditioned[:, 0]
        scores = self.query(summaries) @ self.objects(name_vectors[1:]).T / math.sqrt(summaries.shape[-1])
        if self.mention_weights is not None:
            scores = scores + features["catalog_mentions"] @ self.mention_weights
        if features.get("query_bias") is not None:
            scores = scores + features["query_bias"]
        return scores.log_softmax(1)

    def distributions(self, conditioned, features, item_distributions, legal_recipes, batch):
        summary = conditioned[batch, 0]
        recipes = legal_recipes[batch]
        skill_logits = self.skill(summary)
        if not recipes:
            skill_logits = skill_logits.masked_fill(torch.arange(len(SKILLS), device=summary.device) == 2, -torch.inf)
        skills = skill_logits.log_softmax(0)
        if "done_penalty" in features:
            terminal = torch.arange(len(SKILLS), device=summary.device) == SKILLS.index("DONE")
            skills = skills - terminal * features["done_penalty"][batch]
        items = item_distributions[batch]
        if not recipes:
            return skills, items, None
        indexes = [features["positions"][batch][(r["item"], r["recipeId"], r["version"])] for r in recipes]
        objects = conditioned[batch, indexes]
        craft = (objects @ self.craft(summary) / math.sqrt(summary.numel())).log_softmax(0)
        param = self.parameters_head(torch.cat((objects, summary.expand_as(objects)), dim=1))
        limits = torch.tensor([r["max"] for r in recipes], device=param.device)
        repetitions = param[:, :64].masked_fill(torch.arange(64, device=param.device)[None] >= limits[:, None], -torch.inf).log_softmax(1)
        station_mask = torch.tensor([[station not in r["stations"] for station in STATIONS] for r in recipes], device=param.device)
        stations = param[:, 64:].masked_fill(station_mask, -torch.inf).log_softmax(1)
        return skills, items, (craft, repetitions, stations)

    def log_probability(self, action, distribution, features, legal):
        skill, items, recipe = distribution
        skill_id = SKILLS.index(action["skill"])
        value = skill[skill_id]
        if skill_id == 1:
            value = value + items[features.ids[action["item"]] - 1]
        if skill_id == 2:
            key = action_key(action)
            index = next(i for i, r in enumerate(legal) if (r["item"], r["recipeId"], r["version"]) == key[1:4])
            value = value + recipe[0][index] + recipe[1][index, key[4] - 1] + recipe[2][index, STATIONS.index(key[5])]
        return value

    def candidates(self, distribution, features, legal, k):
        skills, items, recipe = distribution
        candidates = [(dict(skill=SKILLS[i]), float(skills[i])) for i in (0, 3, 4)]
        values, indexes = torch.topk(items + skills[1], min(k, len(features.names)))
        candidates.extend((dict(skill="recipes", item=features.names[int(i)]), float(value)) for value, i in zip(values, indexes))
        if recipe is not None:
            craft, repetitions, stations = recipe
            scores = skills[2] + craft[:, None, None] + repetitions[:, :, None] + stations[:, None, :]
            values, indexes = torch.topk(scores.flatten(), min(k, scores.numel()))
            for value, index in zip(values, indexes.tolist()):
                if not torch.isfinite(value):
                    continue
                recipe_index, offset = divmod(index, 128)
                reps, station = divmod(offset, 2)
                item = legal[recipe_index]
                action = dict(skill="craft", item=item["item"], recipeId=item["recipeId"],
                              version=item["version"], repetitions=reps + 1, station=STATIONS[station])
                candidates.append((action, float(value)))
        return sorted(candidates, key=lambda x: x[1], reverse=True)[:k]

    def forecast(self, latent, action, features, state_features, row):
        return self.forecast_many(latent, [action], features, state_features, [row])[0]

    def forecast_many(self, latent, actions, features, state_features, rows=None):
        rows = list(range(len(actions))) if rows is None else rows
        tokens = latent[rows, 0]
        kinds = [SKILLS.index(action["skill"]) for action in actions]
        item_ids = [features.ids.get(action.get("item"), 0) for action in actions]
        item_tokens = self.objects(features.items[item_ids])
        objects = torch.stack([
            latent[row, state_features["positions"][row][action_key(action)[1:4]]] if kind == 2 else item_tokens[index]
            for index, (row, action, kind) in enumerate(zip(rows, actions, kinds))
        ])
        parameters = tokens.new_tensor([[scale(action.get("repetitions")), action.get("station") == "table",
                                         scale(action.get("recipeId"))] for action in actions])
        skills = self.action_skill.weight[kinds] + self.action_values(parameters)
        prediction = self.predictor(torch.cat((tokens, objects, skills), dim=-1))
        return prediction

    @torch.no_grad()
    def update_target(self, decay):
        for target, online in zip(self.target_encoder.parameters(), self.state_encoder.parameters()):
            target.lerp_(online, 1 - decay)
