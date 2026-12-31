# # AnimalGPT — a domain-specific language model from scratch
# **Portfolio project | Python · PyTorch · BPE · decoder-only Transformer**
# 
# Build an original GPT-style model from randomly initialized parameters to animal-domain text generation and optional question answering. The notebook follows the next-token modeling concepts introduced in Andrej Karpathy's *Let's build GPT*, but uses a custom dataset, batched Q/K/V attention, BPE, three-way species-group splitting, a bigram comparison, factual QA tests, model checkpoints and a Gradio demo.
# 
# **Run in Google Colab:** Runtime → Change runtime type → GPU (recommended), then run cells in order. No API keys or pretrained model weights. Internet is needed for missing Python packages and optional article collection. A small generated starter corpus is built in, so downloading articles is not necessary.
# 
# **Important:** The starter facts are educational notes, not a verified scientific database. Text generation may be wrong. This is a small language model, not an expert animal-care or conservation authority. The notebook starts untrained; metrics appear only after you run it.

# ## 1. Install dependencies and set up the experiment
# The default configuration selects a lighter run on CPU and a larger one on GPU. The optional Wikipedia collector increases the amount and variety of text. Set `FETCH_WIKIPEDIA = False` to run with just the embedded corpus. For actual portfolio results, use a larger curated corpus and increase training steps after measuring the baseline.

import sys, subprocess, importlib.util
packages = {"torch": "torch>=2.1", "tokenizers": "tokenizers>=0.15", "matplotlib": "matplotlib", "gradio": "gradio"}
missing = [package for module, package in packages.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import os, re, json, math, random, time, hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode, quote
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(min(4, os.cpu_count() or 1))
OUTPUT = Path("animalgpt_output")
OUTPUT.mkdir(exist_ok=True)

FETCH_WIKIPEDIA = True          # change to False for offline corpus only
WIKIPEDIA_CONTACT = ""          # optionally add a contact URL/email to User-Agent
MAX_ARTICLE_CHARS = 18000       # per animal, after cleaning
EXTRA_JSONL = ""               # optional path to your own licensed data
USE_FAST_ATTENTION = DEVICE.type == "cuda"  # False = explicit attention formula
VOCAB_TARGET = 2048
TRAIN_STEPS = 1600 if DEVICE.type == "cuda" else 300
EVAL_EVERY = 200 if DEVICE.type == "cuda" else 50
BATCH_SIZE = 32 if DEVICE.type == "cuda" else 8
CONTEXT = 128 if DEVICE.type == "cuda" else 64
EMBED_DIM = 128 if DEVICE.type == "cuda" else 64
HEADS = 4
LAYERS = 4 if DEVICE.type == "cuda" else 2
DROPOUT = 0.1
LEARNING_RATE = 3e-4
RUN_QA_FINETUNE = True
QA_STEPS = 350 if DEVICE.type == "cuda" else 120
print("Device:", DEVICE, "| Training steps:", TRAIN_STEPS)


# ## 2. Prepare a custom animal dataset
# The embedded starter set consists of original, short, structured educational descriptions of 94 animal taxa (some are broader groups rather than species). Fields are name, animal group, habitat, diet and a notable adaptation. The starter set is intentionally small and template-based, not independently fact-checked; it is a smoke-test corpus.
# 
# Optional expansion retrieves plaintext English Wikipedia animal articles. The collector retains the page URL, revision information, retrieval date and license notice. Article text is generally CC BY-SA 4.0; check each page for additional terms and attribution before redistribution. Cache the first download for repeatability. Do not publish external content or derived corpus without reviewing applicable terms.
# 
# References: [MediaWiki content API](https://www.mediawiki.org/wiki/API:Get_the_contents_of_a_page), [Wikimedia reuse terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

SEED_TABLE = """African bush elephant|mammal|African savannas and woodlands|grasses, leaves, bark and fruit|Its trunk is used for breathing, drinking and grasping objects.
Asian elephant|mammal|forests and grasslands of Asia|grasses, leaves, bark and fruit|Its ears are smaller than those of African elephants.
Bengal tiger|mammal|forests and grasslands of the Indian subcontinent|deer and wild pigs|Its striped coat provides camouflage among vegetation.
Lion|mammal|African savannas and grasslands|large grazing mammals|Lions often live in social groups called prides.
Cheetah|mammal|open African grasslands and savannas|small and medium-sized antelopes|Its slender body is adapted for rapid running.
Leopard|mammal|forests, savannas and mountains in Africa and Asia|various mammals and birds|It is a skilled climber and often rests in trees.
Snow leopard|mammal|high mountains of Central and South Asia|wild sheep and goats|Its long, thick tail helps with balance and warmth.
Jaguar|mammal|forests and wetlands of the Americas|mammals, fish and reptiles|It is a strong swimmer with a spotted coat.
Polar bear|mammal|Arctic sea ice and coastal regions|mainly seals|Its thick fur and body fat help retain heat.
Brown bear|mammal|forests, mountains and tundra|berries, roots, insects and animals|Many populations spend the cold season in dens.
Giant panda|mammal|mountain forests of central China|mostly bamboo|Its wrist structure forms a useful false thumb for gripping bamboo.
Red panda|mammal|temperate Himalayan forests|mostly bamboo, with other plant foods|Its bushy tail helps it balance in trees.
Koala|mammal|eucalyptus woodlands of eastern Australia|eucalyptus leaves|It spends much of its time resting in trees.
Red kangaroo|mammal|dry inland grasslands and scrublands of Australia|grasses and other vegetation|Its powerful hind legs enable hopping locomotion.
Common wombat|mammal|woodlands and grasslands of southeastern Australia|grasses, roots and other plants|Its strong claws help excavate burrows.
Platypus|mammal|freshwater streams and rivers of eastern Australia|aquatic invertebrates|It is an egg-laying mammal that detects prey with its bill.
Short-beaked echidna|mammal|Australian forests, grasslands and arid habitats|ants and termites|It has protective spines and a long sticky tongue.
Tasmanian devil|mammal|forests and scrublands of Tasmania|carrion and small animals|It is a nocturnal marsupial with powerful jaws.
Giraffe|mammal|African savannas and open woodlands|leaves and shoots from trees|Its long neck allows it to browse high vegetation.
Plains zebra|mammal|eastern and southern African grasslands|grasses|Each animal has an individual pattern of black and white stripes.
Common hippopotamus|mammal|rivers and lakes of sub-Saharan Africa|mostly grasses|It spends much of the day in water and grazes on land.
White rhinoceros|mammal|African grasslands and savannas|grasses|Its broad lips are suited to grazing.
Meerkat|mammal|dry southern African grasslands and deserts|insects and other small animals|Members of a group take turns watching for threats.
Gray wolf|mammal|forests, tundra and grasslands of the Northern Hemisphere|mainly hoofed mammals|Wolves communicate through vocalizations, scent and body posture.
Red fox|mammal|forests, grasslands and urban areas|rodents, insects, fruit and other foods|It can adapt to a wide range of habitats.
Arctic fox|mammal|Arctic tundra|small mammals, birds and carrion|Many individuals grow a white winter coat.
Fennec fox|mammal|Sahara and other North African deserts|insects, small animals and plant foods|Its enormous ears help dissipate heat.
European rabbit|mammal|grasslands, scrublands and woodland edges|grasses and other vegetation|It often shelters in underground burrow systems.
North American beaver|mammal|rivers, streams and ponds in North America|bark, twigs and aquatic plants|It modifies waterways by building dams and lodges.
Capybara|mammal|wetlands and rivers of South America|grasses and aquatic plants|It is a large semi-aquatic rodent.
Brown-throated sloth|mammal|Central and South American tropical forests|leaves|Its curved claws help it hang from branches.
Giant anteater|mammal|grasslands and forests of Central and South America|ants and termites|Its elongated snout and sticky tongue help capture insects.
Chimpanzee|mammal|forests and woodlands of tropical Africa|fruit, leaves, insects and occasional meat|Chimpanzees use tools and cooperate socially.
Western gorilla|mammal|tropical forests of West and Central Africa|fruit, leaves and stems|It typically lives in social groups.
Bornean orangutan|mammal|rainforests of Borneo|mostly fruit and other plant foods|Its long arms are adapted to moving through trees.
Ring-tailed lemur|mammal|dry forests and scrublands of Madagascar|fruit, leaves and flowers|It uses scent signals and a long striped tail in social communication.
Blue whale|mammal|oceans around the world|krill|Its baleen filters small prey from seawater.
Humpback whale|mammal|oceans around the world|krill and small fish|It performs complex songs and migrates seasonally.
Common bottlenose dolphin|mammal|coastal and offshore temperate and tropical waters|fish and squid|It uses echolocation to locate objects and prey.
Orca|mammal|oceans from polar to tropical regions|fish or marine mammals, depending on population|Its social groups can have distinctive hunting traditions.
Walrus|mammal|Arctic coastal waters and sea ice|mainly bottom-dwelling invertebrates|Its sensitive whiskers help locate food underwater.
Harbour seal|mammal|temperate and Arctic coastal waters|fish and other marine prey|Its streamlined body is adapted for swimming.
Dugong|mammal|warm shallow coastal waters of the Indo-Pacific|seagrass|It grazes on underwater meadows.
Emperor penguin|bird|Antarctic sea ice and surrounding waters|fish, squid and krill|Adults huddle together to conserve warmth during severe cold.
Little penguin|bird|coasts of southern Australia and New Zealand|small fish and other marine prey|It is the smallest living penguin species.
Ostrich|bird|African savannas and semi-arid plains|mainly plant foods, with some insects|It is flightless and runs on powerful legs.
Emu|bird|Australian woodland, grassland and scrubland|seeds, fruits, shoots and insects|It is a large flightless bird with long legs.
Southern cassowary|bird|tropical rainforests of northeastern Australia and New Guinea|mainly fallen fruit|It disperses seeds through the forest.
Bald eagle|bird|North American lakes, rivers and coasts|mostly fish|It builds large nests in tall trees or on cliffs.
Peregrine falcon|bird|open habitats, cliffs and cities around the world|mainly other birds|It dives at high speed when hunting.
Barn owl|bird|open farmland and grassland around the world|mainly small mammals|Its facial disc helps collect sound for hunting.
Rainbow lorikeet|bird|Australian coastal forests and urban areas|nectar, pollen and fruit|Its brush-tipped tongue collects nectar from flowers.
Laughing kookaburra|bird|eastern Australian forests and woodlands|insects and small vertebrates|It is known for its distinctive laughing call.
Sulphur-crested cockatoo|bird|Australian and New Guinean forests and urban habitats|seeds, nuts, roots and fruit|It raises a prominent yellow crest.
Common raven|bird|forests, mountains, tundra and deserts|carrion, insects, seeds and other foods|It shows flexible problem-solving behaviour.
Greater flamingo|bird|shallow salty lagoons and wetlands|small aquatic organisms|Its specialized bill filters food from water.
Atlantic puffin|bird|North Atlantic coasts and offshore waters|small fish|It nests in burrows and swims using its wings.
Wandering albatross|bird|Southern Ocean and remote islands|squid and fish|Its long wings enable efficient soaring over oceans.
Komodo dragon|reptile|dry forests and savannas on Indonesian islands|deer, pigs and carrion|It is a large monitor lizard with a keen sense of smell.
Saltwater crocodile|reptile|tropical estuaries, rivers and coastal waters|fish, birds and mammals|Its eyes and nostrils sit high on its head.
Green sea turtle|reptile|tropical and subtropical oceans|adult diets often include seagrass and algae|Females return to beaches to lay eggs.
Leatherback sea turtle|reptile|oceans from tropical to temperate regions|mainly jellyfish|Its flexible shell is covered by leathery skin.
Galapagos giant tortoise|reptile|the Galapagos Islands|grasses, leaves and cactus|Its shell provides protection and its slow metabolism supports long life.
Green iguana|reptile|tropical forests of Central and South America|primarily leaves, flowers and fruit|It is an agile climber with a long tail.
Central bearded dragon|reptile|arid and semi-arid Australia|plants and insects|It can expand the spiny skin beneath its chin.
Veiled chameleon|reptile|woodlands and shrublands of the Arabian Peninsula|mostly insects|Its eyes can move independently while searching for prey.
Reticulated python|reptile|forests and wetlands of Southeast Asia|birds and mammals|It subdues prey by constriction.
King cobra|reptile|forests of South and Southeast Asia|mainly other snakes|Females construct nests for their eggs.
Axolotl|amphibian|freshwater canals and lakes around Xochimilco in Mexico|aquatic invertebrates and small animals|It usually retains external gills as an adult.
American bullfrog|amphibian|ponds, lakes and marshes of North America|insects and other small animals|Adults produce deep calls during the breeding season.
Poison dart frog|amphibian|tropical Central and South American forests|small arthropods|Many species have bright warning coloration.
Fire salamander|amphibian|European woodland|worms, insects and other invertebrates|Its contrasting dark and yellow markings can warn predators.
Cane toad|amphibian|tropical and subtropical terrestrial habitats|insects and other small animals|It has defensive glands behind its eyes.
Great white shark|fish|temperate and subtropical coastal and offshore waters|fish and marine mammals|Its sensory systems detect movement and chemical signals.
Whale shark|fish|warm oceans|plankton and small nekton|It filters food from water using its large mouth.
Common clownfish|fish|tropical coral reefs of the Indo-Pacific|algae and small invertebrates|It lives in association with sea anemones.
Atlantic salmon|fish|North Atlantic waters and freshwater rivers|invertebrates and small fish|It migrates between freshwater and the ocean.
Ocean sunfish|fish|temperate and tropical oceans|a variety of small marine organisms|Its laterally flattened body has large dorsal and anal fins.
Giant Pacific octopus|mollusk|North Pacific coastal habitats|crabs, shellfish and other marine animals|Its arms have suckers that help explore and grasp objects.
Common cuttlefish|mollusk|eastern Atlantic and Mediterranean coastal waters|crustaceans and fish|It changes skin patterns rapidly for camouflage and communication.
Chambered nautilus|mollusk|deep reef slopes of the Indo-Pacific|small animals and carrion|Gas-filled shell chambers help control buoyancy.
Monarch butterfly|insect|open habitats with milkweed and flowering plants|nectar as an adult and milkweed as a caterpillar|Some populations undertake long seasonal migrations.
Western honey bee|insect|flower-rich habitats around the world|nectar and pollen|Workers communicate food locations using dances.
European mantis|insect|grasslands, gardens and shrublands|other insects|Its grasping forelegs help catch prey.
Seven-spot ladybird|insect|gardens, fields and meadows|mainly aphids|Its bright wing cases may discourage predators.
Goliath beetle|insect|tropical African forests|fruit and sap as an adult|It is among the largest beetles by mass.
Common blue damselfly|insect|freshwater wetlands and surrounding vegetation|other insects|Its aquatic juvenile stage develops before it becomes a flying adult.
Leafcutter ant|insect|tropical forests of the Americas|a fungus cultivated using plant material|Workers cut and transport leaves to underground nests.
Tarantula|arachnid|various tropical, subtropical and dry terrestrial habitats|insects and other small animals|Many species rely on vibration sensing and ambush hunting.
Emperor scorpion|arachnid|tropical West African forests|insects and other invertebrates|It uses large pincers to grasp prey.
American lobster|crustacean|rocky North Atlantic seafloors|mollusks, worms and other bottom-dwelling organisms|Its large claws are used for feeding and defense.
Japanese spider crab|crustacean|deep coastal waters near Japan|small animals and carrion|It has very long legs relative to its body.
Sea otter|mammal|North Pacific coastal waters|sea urchins, crabs and shellfish|It may use stones to open hard-shelled prey.
Dingo|mammal|Australian deserts, grasslands and forests|mammals, reptiles and other available foods|It is a free-ranging canid adapted to diverse environments."""

facts = []
for line in SEED_TABLE.splitlines():
    name, group, habitat, diet, trait = line.split("|")
    facts.append(dict(animal=name, group=group, habitat=habitat, diet=diet, trait=trait))
assert len({r["animal"] for r in facts}) == len(facts)

def seed_text(r):
    return (
        f"Animal profile: {r['animal']}. "
        f"Animal group: {r['group']}. "
        f"Typical habitat: {r['habitat']}. "
        f"Diet: {r['diet']}. "
        f"Notable adaptation or behaviour: {r['trait']}"
    )

documents = [
    {"animal": r["animal"], "text": seed_text(r),
     "source": "Original educational starter notes (not independently verified)",
     "license": "Starter project notes", "kind": "starter"}
    for r in facts
]
print(f"Starter corpus: {len(documents)} animal profiles")
print(documents[0]["text"])


from datetime import datetime, timezone

def clean_text(text):
    # Preserve natural punctuation; remove section markup and excess whitespace.
    text = re.sub(r"(?m)^=+\s*(.*?)\s*=+\s*$", r"\1", text)
    text = re.sub(r"[\t\r ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def fetch_article(animal):
    params = {
        "action": "query", "prop": "extracts|info|revisions",
        "titles": animal, "redirects": 1, "explaintext": 1,
        "inprop": "url", "rvprop": "ids", "format": "json",
        "formatversion": 2, "maxlag": 5
    }
    endpoint = "https://en.wikipedia.org/w/api.php?" + urlencode(params)
    ua = "AnimalGPT-EducationalNotebook/1.0"
    if WIKIPEDIA_CONTACT.strip():
        ua += " (" + WIKIPEDIA_CONTACT.strip() + ")"
    request = Request(endpoint, headers={"User-Agent": ua, "Accept": "application/json"})
    with urlopen(request, timeout=20) as response:
        payload = json.load(response)
    if "error" in payload:
        raise RuntimeError(payload["error"])
    page = payload["query"]["pages"][0]
    text = clean_text(page.get("extract", ""))[:MAX_ARTICLE_CHARS]
    if len(text) < 500 or "may refer to:" in text[:200].lower():
        return None
    revision = page.get("revisions", [{}])[0].get("revid")
    return {
        "animal": animal, "text": text, "kind": "wikipedia",
        "title": page["title"], "pageid": page["pageid"],
        "source": page.get("fullurl", "https://en.wikipedia.org/wiki/" + quote(page["title"].replace(" ", "_"))),
        "revision_id": revision,
        "revision_url": (f"https://en.wikipedia.org/w/index.php?oldid={revision}" if revision else None),
        "license": "CC BY-SA 4.0; additional terms may apply",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "changes": "Plaintext extraction, whitespace cleanup, truncation",
        "retrieved_utc": datetime.now(timezone.utc).isoformat()
    }

cache = OUTPUT / "wikipedia_cache.jsonl"
if FETCH_WIKIPEDIA:
    cached = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cached[row["animal"]] = row
    failures = 0
    consecutive = 0
    for i, fact in enumerate(facts, 1):
        name = fact["animal"]
        if name in cached:
            continue
        try:
            row = fetch_article(name)
            if row:
                cached[name] = row
                with cache.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            consecutive = 0
        except Exception as exc:
            failures += 1
            consecutive += 1
            print(f"Skipped {name}: {str(exc)[:120]}")
            if consecutive >= 3:
                print("Stopping article requests after 3 consecutive errors; using available corpus.")
                break
        if i % 10 == 0:
            print(f"Article progress: {i}/{len(facts)}")
        time.sleep(1.0)
    documents.extend(cached.values())
    print("Wikipedia documents:", len(cached), "| Request failures:", failures)
else:
    print("Wikipedia collection disabled.")

# Optional: add your own licensed documents. Each JSONL line must have
# animal, text, source and license. Use canonical animal names consistently.
if EXTRA_JSONL:
    for line in Path(EXTRA_JSONL).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not all(isinstance(row.get(k), str) and row[k].strip()
                   for k in ("animal", "text", "source", "license")):
            raise ValueError("Each extra JSONL row needs animal, text, source, license.")
        row["kind"] = "user_supplied"
        documents.append(row)

# Deduplicate identical documents and identical Wikipedia page IDs.
seen_hash, seen_page = set(), set()
deduped = []
for row in documents:
    row = dict(row)
    row["animal"] = row["animal"].strip()
    row["text"] = clean_text(row["text"])
    digest = hashlib.sha256(row["text"].casefold().encode("utf-8")).hexdigest()
    pageid = row.get("pageid")
    if not row["text"] or digest in seen_hash or (pageid is not None and pageid in seen_page):
        continue
    seen_hash.add(digest)
    if pageid is not None:
        seen_page.add(pageid)
    deduped.append(row)
documents = deduped
print("Total documents:", len(documents))
print("Total characters:", sum(len(d["text"]) for d in documents))


# ## 3. Train/validation/test split
# Split by animal name, not by random chunks of the same document. All documents labeled with an animal stay in one split. Train is about 80%, validation 10%, test 10%. Test is held out until the final evaluation. Because articles can mention related animals, this is not a guarantee of zero factual overlap; also normalize aliases when adding data.

# Normalize group keys without changing display names.
def group_key(name):
    return " ".join(name.casefold().split())

groups = sorted({group_key(d["animal"]) for d in documents})
random.Random(SEED).shuffle(groups)
n = len(groups)
assert n >= 10
n_val = max(1, round(0.1 * n))
n_test = max(1, round(0.1 * n))
split_groups = {
    "train": set(groups[:n - n_val - n_test]),
    "val": set(groups[n - n_val - n_test:n - n_test]),
    "test": set(groups[n - n_test:])
}
splits = {s: [d for d in documents if group_key(d["animal"]) in g]
          for s, g in split_groups.items()}
assert not (split_groups["train"] & split_groups["val"] or
            split_groups["train"] & split_groups["test"] or
            split_groups["val"] & split_groups["test"])

for s, docs in splits.items():
    print(s, "| animals:", len(split_groups[s]), "| docs:", len(docs),
          "| chars:", sum(len(d["text"]) for d in docs))
    (OUTPUT / f"{s}.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs),
        encoding="utf-8")
(OUTPUT / "data_manifest.json").write_text(
    json.dumps([{k:v for k,v in d.items() if k != "text"} for d in documents], indent=2, ensure_ascii=False),
    encoding="utf-8")


# ## 4. Train a byte-level BPE tokenizer from scratch
# Unlike character tokenization, BPE learns frequent subword units. The base byte alphabet can represent previously unseen characters. The tokenizer is trained **only** on training documents; validation and test are encoded with the same vocabulary.

SPECIAL = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = ByteLevelDecoder()
trainer = BpeTrainer(
    vocab_size=VOCAB_TARGET, min_frequency=2,
    special_tokens=SPECIAL, initial_alphabet=ByteLevel.alphabet(),
    show_progress=True
)
tokenizer.train_from_iterator((d["text"] for d in splits["train"]), trainer=trainer)
tokenizer.save(str(OUTPUT / "tokenizer.json"))
PAD, BOS, EOS, UNK = [tokenizer.token_to_id(s) for s in SPECIAL]
VOCAB = tokenizer.get_vocab_size()

def encode(text):
    return tokenizer.encode(text, add_special_tokens=False).ids

def decode(ids):
    return tokenizer.decode(list(ids), skip_special_tokens=True)

sample = "An elephant lives in woodland."
assert decode(encode(sample)) == sample
print("Vocabulary:", VOCAB)
print("Sample:", sample)
print("Token IDs:", encode(sample))
print("Subwords:", tokenizer.encode(sample).tokens)

def encode_docs(docs):
    ids = []
    for d in docs:
        ids.extend([BOS] + encode(d["text"]) + [EOS])
    return torch.tensor(ids, dtype=torch.long)
streams = {s: encode_docs(docs) for s, docs in splits.items()}
for s, ids in streams.items():
    if len(ids) <= CONTEXT:
        raise ValueError(f"{s} has too few tokens; decrease CONTEXT or add data")
    print(s, "tokens:", len(ids))


# ## 5. Batches: inputs and targets
# For a context window of T tokens, target token at each position is the following token. Document separators are represented by BOS/EOS. The training batches sample windows from the training stream; validation/test evaluation uses sequential, non-overlapping target windows.

batch_rng = torch.Generator().manual_seed(SEED + 1)

def get_batch(split="train", generator=None):
    stream = streams[split]
    offsets = torch.randint(len(stream) - CONTEXT, (BATCH_SIZE,), generator=generator)
    positions = offsets[:, None] + torch.arange(CONTEXT + 1)
    chunks = stream[positions]
    return chunks[:, :-1].to(DEVICE), chunks[:, 1:].to(DEVICE)

def eval_batches(split, max_batches=None):
    stream = streams[split]
    starts = list(range(0, len(stream)-1, CONTEXT))
    for i in range(0, len(starts), BATCH_SIZE):
        if max_batches is not None and i // BATCH_SIZE >= max_batches:
            break
        chunks = [stream[j:j + CONTEXT + 1] for j in starts[i:i+BATCH_SIZE]]
        x = torch.full((len(chunks), CONTEXT), PAD, dtype=torch.long)
        y = torch.full_like(x, -100)
        for k, chunk in enumerate(chunks):
            length = len(chunk)-1
            x[k, :length] = chunk[:-1]
            y[k, :length] = chunk[1:]
        yield x.to(DEVICE), y.to(DEVICE)

xb, yb = get_batch(generator=batch_rng)
print("X:", xb.shape, "Y:", yb.shape)
print("Sample input:", decode(xb[0].tolist())[:250])
print("Sample target:", decode(yb[0].tolist())[:250])


# ## 6. Implement the decoder-only Transformer
# **No pretrained models and no Transformer library.** We implement learnable token and position embeddings, a fused Q/K/V linear projection, head reshaping, causal masking, scaled dot-product attention, output projection, GELU feed-forward network, pre-normalization and residual connections. Multi-head attention is vectorized rather than looping over heads.
# 
# For GPU efficiency, the optional PyTorch SDPA path performs the same causal attention operation using an optimized kernel. Set `USE_FAST_ATTENTION=False` to execute the explicit mathematical implementation: softmax(QKᵀ / √d + causal mask) V.
# 
# Reference: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

@dataclass
class Config:
    vocab_size: int
    context: int = 128
    embed_dim: int = 128
    heads: int = 4
    layers: int = 4
    dropout: float = 0.1
    fast_attention: bool = False

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.embed_dim % cfg.heads == 0
        self.heads = cfg.heads
        self.head_dim = cfg.embed_dim // cfg.heads
        self.dropout_p = cfg.dropout
        self.fast = cfg.fast_attention
        self.qkv = nn.Linear(cfg.embed_dim, 3 * cfg.embed_dim, bias=False)
        self.proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.register_buffer("mask", torch.ones(cfg.context, cfg.context, dtype=torch.bool).tril(), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # (B,T,C) -> (B,H,T,D), with all heads processed together.
        q, k, v = [a.reshape(B, T, self.heads, self.head_dim).transpose(1, 2)
                   for a in (q, k, v)]
        if self.fast:
            z = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
            weights = self.dropout(scores.softmax(dim=-1))
            z = weights @ v
        z = z.transpose(1, 2).contiguous().reshape(B, T, C)
        return self.dropout(self.proj(z))

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.embed_dim, 4 * cfg.embed_dim),
            nn.GELU(),
            nn.Linear(4 * cfg.embed_dim, cfg.embed_dim),
            nn.Dropout(cfg.dropout)
        )
    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.embed_dim)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.embed_dim)
        self.ffn = FeedForward(cfg)
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))

class AnimalGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.pos_embed = nn.Embedding(cfg.context, cfg.embed_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg.layers)])
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.lm_head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        # Weight tying: output vocabulary matrix shares token embeddings.
        self.lm_head.weight = self.token_embed.weight

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.cfg.context:
            raise ValueError("Input exceeds configured context length")
        positions = torch.arange(T, device=idx.device)
        x = self.dropout(self.token_embed(idx) + self.pos_embed(positions))
        x = self.blocks(x)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.cfg.vocab_size),
                targets.reshape(-1), ignore_index=-100
            )
        return logits, loss

cfg = Config(VOCAB, CONTEXT, EMBED_DIM, HEADS, LAYERS, DROPOUT, USE_FAST_ATTENTION)
model = AnimalGPT(cfg).to(DEVICE)
parameters = sum(p.numel() for p in model.parameters())
print("Trainable parameters:", f"{parameters:,}")
print(asdict(cfg))


# ### Verify the architecture before training
# Test input/output shape, finite loss, backward gradients, causal masking (future changes cannot change earlier predictions), and equivalence of the explicit and optimized attention paths with dropout disabled.

model.eval()
with torch.no_grad():
    x, y = get_batch(generator=torch.Generator().manual_seed(SEED+2))
    logits, loss = model(x, y)
    assert logits.shape == (BATCH_SIZE, CONTEXT, VOCAB)
    assert torch.isfinite(loss)
    changed = x.clone()
    cut = CONTEXT // 2
    changed[:, cut:] = (changed[:, cut:] + 1) % VOCAB
    modified, _ = model(changed)
    assert torch.allclose(logits[:, :cut], modified[:, :cut], atol=1e-4, rtol=1e-4), "Causal mask failed"
    # Compare both attention implementations on an actual block.
    attention = model.blocks[0].attn
    features = model.token_embed(x[:2, :8])
    old = attention.fast
    attention.fast = False
    manual = attention(features)
    attention.fast = True
    optimized = attention(features)
    attention.fast = old
    assert torch.allclose(manual, optimized, atol=1e-4, rtol=1e-3)
model.train()
_, loss = model(x, y)
loss.backward()
assert model.token_embed.weight.grad is not None
assert torch.isfinite(model.token_embed.weight.grad).all()
model.zero_grad(set_to_none=True)
print("Shape, causal mask, attention implementation and gradient tests passed.")


# ## 7. Establish a bigram baseline
# The baseline uses smoothed adjacent-token counts and only sees the previous token. Compare it with AnimalGPT using the very same tokenizer, data splits and evaluation windows. This provides evidence that the Transformer is learning more than a token transition table.

train_ids = streams["train"]
counts = torch.bincount(
    train_ids[:-1] * VOCAB + train_ids[1:], minlength=VOCAB * VOCAB
).reshape(VOCAB, VOCAB).float()
counts += 0.1  # additive smoothing avoids zero probabilities
bigram_log_probs = (counts / counts.sum(dim=1, keepdim=True)).log().to(DEVICE)
del counts

@torch.no_grad()
def evaluate(net, split, max_batches=None):
    if net is not None:
        was_training = net.training
        net.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    for x, y in eval_batches(split, max_batches):
        valid = (y != -100)
        if net is None:
            logp = bigram_log_probs[x[valid]]
            truth = y[valid]
            total_loss += F.nll_loss(logp, truth, reduction="sum").item()
            total_correct += (logp.argmax(dim=-1) == truth).sum().item()
        else:
            logits, _ = net(x)
            total_loss += F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1),
                                         ignore_index=-100, reduction="sum").item()
            total_correct += ((logits.argmax(dim=-1) == y) & valid).sum().item()
        total_tokens += valid.sum().item()
    if net is not None:
        net.train(was_training)
    if not total_tokens:
        raise ValueError("No evaluation tokens")
    ce = total_loss / total_tokens
    return {"loss": ce, "perplexity": math.exp(min(ce, 50)),
            "accuracy": total_correct / total_tokens, "tokens": total_tokens}

print("Bigram validation:", evaluate(None, "val"))


# ## 8. Pretrain AnimalGPT
# Next-token cross-entropy, AdamW, warmup + cosine schedule, gradient clipping, and validation-based checkpoint selection. Train starts from random initialization. Validation is never backpropagated through. The learning curves evaluate a fixed subset of training windows and all validation windows, with a cap for larger user-supplied datasets.

def save_checkpoint(net, path, stage, step, metrics=None):
    torch.save({"config": asdict(net.cfg), "model_state": net.state_dict(),
                "stage": stage, "step": step, "metrics": metrics or {}}, path)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.1)
warmup = max(1, min(100, TRAIN_STEPS // 10))
def lr_scale(step):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1, (step - warmup) / max(1, TRAIN_STEPS - warmup))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

history = []
best_val = float("inf")
started = time.perf_counter()
model.train()
for step in range(TRAIN_STEPS + 1):
    # Evaluate initial state, then periodically, including final step.
    if step % EVAL_EVERY == 0 or step == TRAIN_STEPS:
        train_m = evaluate(model, "train", max_batches=12)
        val_m = evaluate(model, "val", max_batches=100)
        history.append({"step": step, "train_loss": train_m["loss"],
                        "val_loss": val_m["loss"], "val_perplexity": val_m["perplexity"]})
        print(f"Step {step:4d} | train CE {train_m['loss']:.3f} | val CE {val_m['loss']:.3f} | val PPL {val_m['perplexity']:.2f}")
        if val_m["loss"] < best_val:
            best_val = val_m["loss"]
            save_checkpoint(model, OUTPUT / "pretrained_best.pt", "pretraining", step, val_m)
    if step == TRAIN_STEPS:
        break
    x, y = get_batch("train", batch_rng)
    for group in optimizer.param_groups:
        group["lr"] = LEARNING_RATE * lr_scale(step)
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

train_seconds = time.perf_counter() - started
print("Wall clock seconds:", round(train_seconds, 1))
best = torch.load(OUTPUT / "pretrained_best.pt", map_location=DEVICE, weights_only=True)
model.load_state_dict(best["model_state"])
model.eval()
(OUTPUT / "training_history.json").write_text(json.dumps(history, indent=2))
print("Restored best validation checkpoint at step", best["step"])


# ## 9. Evaluate the model
# Report actual validation and test cross-entropy, perplexity and next-token accuracy. Perplexity comparisons are meaningful only with the same tokenization and evaluation data. Accuracy measures exact next-token predictions, not factual accuracy.

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot([r["step"] for r in history], [r["train_loss"] for r in history], marker="o", label="Train")
ax.plot([r["step"] for r in history], [r["val_loss"] for r in history], marker="o", label="Validation")
ax.set(xlabel="Training steps", ylabel="Cross-entropy", title="AnimalGPT learning curves")
ax.grid(alpha=.25)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT / "loss_curves.png", dpi=160)
plt.show()

results = {
    "bigram": {s: evaluate(None, s) for s in ("val", "test")},
    "animalgpt": {s: evaluate(model, s) for s in ("val", "test")},
    "parameter_count": parameters,
    "training_seconds": train_seconds,
    "config": asdict(cfg),
    "corpus_documents": {s: len(d) for s, d in splits.items()},
    "corpus_tokens": {s: len(t) for s, t in streams.items()},
    "seed": SEED
}
for name in ("bigram", "animalgpt"):
    print(name)
    for s in ("val", "test"):
        r = results[name][s]
        print(f"  {s}: CE={r['loss']:.3f}, PPL={r['perplexity']:.2f}, accuracy={100*r['accuracy']:.1f}%, tokens={r['tokens']}")
(OUTPUT / "metrics.json").write_text(json.dumps(results, indent=2))


# ## 10. Autoregressive text generation
# Repeatedly sample the next token from the final position, append it, and stop at EOS or a maximum length. Temperature and top-k control sampling. This produces continuation text from the pretrained model, not necessarily factual answers.

@torch.no_grad()
def generate(net, prompt, max_new_tokens=120, temperature=0.8, top_k=40, greedy=False):
    if temperature <= 0 or top_k < 1 or max_new_tokens < 0:
        raise ValueError("Invalid sampling parameters.")
    net.eval()
    ids = [BOS] + encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    generated = []
    for _ in range(int(max_new_tokens)):
        logits, _ = net(idx[:, -net.cfg.context:])
        scores = logits[:, -1, :].clone() / temperature
        scores[:, [PAD, BOS, UNK]] = float("-inf")
        if greedy:
            next_id = int(scores.argmax(-1).item())
        else:
            k = min(int(top_k), scores.shape[-1])
            values, _ = scores.topk(k)
            scores = scores.masked_fill(scores < values[:, -1:], float("-inf"))
            next_id = int(torch.multinomial(scores.softmax(-1), 1).item())
        if next_id == EOS:
            break
        generated.append(next_id)
        idx = torch.cat([idx, torch.tensor([[next_id]], device=DEVICE)], dim=1)
    # Decode together to preserve initial byte boundary spacing.
    return decode(ids + generated)

for prompt in ["Animal profile: Red kangaroo.", "The habitat of the blue whale", "The giant panda"]:
    print("PROMPT:", prompt)
    print(generate(model, prompt, max_new_tokens=80), "\n")


# ## 11. Optional supervised QA fine-tuning
# Pretraining learns continuation. A separate phase teaches the model to answer prompts formatted as `Question: ... Answer:`. This uses original structured starter facts, not a pretrained chatbot. Only answer tokens (including EOS) contribute to loss. Do not fine-tune on validation/test animal groups.
# 
# The evaluation has three questions per held-out animal (group, habitat, diet). Exact match is deliberately strict; semantically correct paraphrases can be scored as wrong, and exact match is not broad factual validation. A four-choice test also scores answers with conditional average log likelihood. It is a small, template-based benchmark on unseen animal IDs, so poor results are expected and are useful to report.

def qa_examples(rows):
    examples = []
    for r in rows:
        for question, field in [
            (f"What animal group does the {r['animal']} belong to?", "group"),
            (f"Where does the {r['animal']} live?", "habitat"),
            (f"What does the {r['animal']} eat?", "diet")
        ]:
            examples.append({"animal": r["animal"], "question": question,
                             "answer": r[field], "field": field})
    return examples

qa_splits = {s: qa_examples([r for r in facts if group_key(r["animal"]) in g])
             for s, g in split_groups.items()}
def qa_prompt(question):
    return f"Question: {question.strip()}\nAnswer:"

def qa_pair(item):
    prefix = [BOS] + encode(qa_prompt(item["question"]))
    answer = encode(" " + item["answer"]) + [EOS]
    ids = prefix + answer
    if len(ids) - 1 > CONTEXT:
        return None
    x = torch.tensor(ids[:-1], dtype=torch.long)
    y = torch.tensor(ids[1:], dtype=torch.long)
    y[:len(prefix)-1] = -100   # first supervised target is first answer token
    return x, y

qa_pairs = {s: [p for item in examples if (p := qa_pair(item)) is not None]
            for s, examples in qa_splits.items()}
print("QA pairs:", {s: len(p) for s,p in qa_pairs.items()})

def qa_batch(pairs):
    length = max(len(x) for x, _ in pairs)
    xb = torch.full((len(pairs), length), PAD, dtype=torch.long)
    yb = torch.full_like(xb, -100)
    for i, (x, y) in enumerate(pairs):
        xb[i, :len(x)] = x
        yb[i, :len(y)] = y
    return xb.to(DEVICE), yb.to(DEVICE)

@torch.no_grad()
def qa_loss(net, pairs):
    net.eval()
    total, n = 0.0, 0
    for i in range(0, len(pairs), BATCH_SIZE):
        x, y = qa_batch(pairs[i:i+BATCH_SIZE])
        _, loss = net(x, y)
        count = (y != -100).sum().item()
        total += loss.item() * count
        n += count
    return total / n if n else float("inf")

qa_model = None
if RUN_QA_FINETUNE:
    if not qa_pairs["train"] or not qa_pairs["val"]:
        raise ValueError("No QA sequences fit; increase CONTEXT.")
    qa_model = AnimalGPT(cfg).to(DEVICE)
    qa_model.load_state_dict(best["model_state"])
    qa_opt = torch.optim.AdamW(qa_model.parameters(), lr=1e-4, weight_decay=0.01)
    qa_rng = random.Random(SEED + 3)
    best_qa = float("inf")
    for step in range(QA_STEPS + 1):
        if step % 50 == 0 or step == QA_STEPS:
            val_qa = qa_loss(qa_model, qa_pairs["val"])
            print(f"QA step {step}: val answer CE {val_qa:.3f}")
            if val_qa < best_qa:
                best_qa = val_qa
                save_checkpoint(qa_model, OUTPUT / "qa_best.pt", "qa_finetuning", step,
                                {"val_answer_loss": val_qa})
        if step == QA_STEPS:
            break
        qa_model.train()
        batch = qa_rng.choices(qa_pairs["train"], k=BATCH_SIZE)
        x, y = qa_batch(batch)
        qa_opt.zero_grad(set_to_none=True)
        _, loss = qa_model(x, y)
        loss.backward()
        nn.utils.clip_grad_norm_(qa_model.parameters(), 1.0)
        qa_opt.step()
    qa_checkpoint = torch.load(OUTPUT / "qa_best.pt", map_location=DEVICE, weights_only=True)
    qa_model.load_state_dict(qa_checkpoint["model_state"])
    qa_model.eval()
else:
    print("QA fine-tuning skipped.")


def normalize_answer(text):
    return " ".join(re.findall(r"\w+", text.casefold()))

def answer_question(net, question, greedy=True):
    prompt = qa_prompt(question)
    result = generate(net, prompt, max_new_tokens=40, temperature=0.7, top_k=20, greedy=greedy)
    return result[len(prompt):].strip().split("\n")[0]

@torch.no_grad()
def score_answer(net, question, candidate):
    pair = qa_pair({"question": question, "answer": candidate})
    if pair is None:
        return float("-inf")
    x, y = qa_batch([pair])
    _, loss = net(x, y)   # answer-token-only cross entropy
    return -loss.item()

def factual_eval(net, items):
    net.eval()
    rr = random.Random(SEED+4)
    records = []
    for item in items:
        predicted = answer_question(net, item["question"])
        candidates = sorted({r[item["field"]] for r in facts if r[item["field"]] != item["answer"]})
        options = [item["answer"]] + rr.sample(candidates, min(3, len(candidates)))
        rr.shuffle(options)
        choice = max(options, key=lambda a: score_answer(net, item["question"], a))
        records.append({**item, "predicted": predicted, "options": options,
                        "choice": choice,
                        "exact_match": normalize_answer(predicted) == normalize_answer(item["answer"]),
                        "mc_correct": choice == item["answer"]})
    n = len(records)
    return {"questions": n,
            "exact_match": sum(r["exact_match"] for r in records)/max(1,n),
            "multiple_choice_accuracy": sum(r["mc_correct"] for r in records)/max(1,n),
            "examples": records}

if qa_model is not None:
    # Include pretrained baseline on identical held-out questions.
    qa_results = {}
    for name, net in [("pretrained", model), ("fine_tuned", qa_model)]:
        report = factual_eval(net, qa_splits["test"])
        qa_results[name] = report
        print(name, {k:v for k,v in report.items() if k != "examples"})
    (OUTPUT / "qa_metrics.json").write_text(json.dumps(qa_results, indent=2))
    for r in qa_results["fine_tuned"]["examples"][:3]:
        print(r["question"], "\nExpected:", r["answer"], "\nGenerated:", r["predicted"], "\n")


# ## 12. Save, reload and export
# The checkpoint contains model weights and architecture configuration; the tokenizer file is required to interpret those weights. No pretrained weights are used. The export archives model files, metrics, learning curve and provenance manifest; downloaded Wikipedia text and cache are deliberately excluded to avoid accidental redistribution. Keep the full corpus locally for reproducibility, subject to its licenses.

def load_animalgpt(checkpoint_path, tokenizer_path):
    global tokenizer, PAD, BOS, EOS, UNK, VOCAB
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    PAD, BOS, EOS, UNK = [tokenizer.token_to_id(s) for s in SPECIAL]
    VOCAB = tokenizer.get_vocab_size()
    state = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    restored_cfg = Config(**state["config"])
    if restored_cfg.vocab_size != VOCAB:
        raise ValueError("Checkpoint and tokenizer vocab sizes differ.")
    restored = AnimalGPT(restored_cfg).to(DEVICE)
    restored.load_state_dict(state["model_state"])
    restored.eval()
    return restored

# Verify a checkpoint can be reloaded.
reloaded = load_animalgpt(OUTPUT / "pretrained_best.pt", OUTPUT / "tokenizer.json")
print("Reloaded:", generate(reloaded, "Animal profile: Koala.", max_new_tokens=30))
del reloaded

import zipfile
include = ["pretrained_best.pt", "qa_best.pt", "tokenizer.json", "training_history.json",
           "metrics.json", "qa_metrics.json", "loss_curves.png", "data_manifest.json"]
with zipfile.ZipFile("AnimalGPT_trained_artifacts.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in include:
        p = OUTPUT / name
        if p.exists() and (name not in ("qa_best.pt", "qa_metrics.json") or qa_model is not None):
            z.write(p, p.name)
print("Saved AnimalGPT_trained_artifacts.zip. Download via Colab's Files panel.")


# ## 13. Interactive Gradio demo
# Choose text completion (pretrained model) or animal QA (fine-tuned model). The demo is hosted from the current notebook process; it is not a permanent deployment. Set share=True only if you intend to create a temporary public link. Outputs may be false, so use the interface as a model experiment rather than a factual resource.

import gradio as gr

def demo_predict(mode, prompt, length, temperature, top_k):
    if not prompt.strip():
        return "Please enter a prompt."
    if mode == "Animal question":
        if qa_model is None:
            return "QA fine-tuning is disabled; select Text continuation."
        return answer_question(qa_model, prompt, greedy=False)
    return generate(model, prompt, int(length), float(temperature), int(top_k))

demo = gr.Interface(
    fn=demo_predict,
    inputs=[
        gr.Radio(["Text continuation", "Animal question"], value="Text continuation", label="Mode"),
        gr.Textbox(label="Prompt", lines=2, placeholder="Animal profile: Koala."),
        gr.Slider(10, 250, value=80, step=10, label="New tokens (continuation)"),
        gr.Slider(0.1, 2.0, value=0.8, step=0.1, label="Temperature (continuation)"),
        gr.Slider(1, 100, value=40, step=1, label="Top-k (continuation)")
    ],
    outputs=gr.Textbox(label="Generated text", lines=8),
    title="AnimalGPT",
    description="A small GPT-style Transformer trained from scratch on an animal corpus. Educational experiment; outputs may be inaccurate."
)
# Run this cell last. In Colab, you may need share=True to open the demo;
# doing so creates a temporary public link. Do not enter private information.
demo.launch(share=False, inline=True)


# ## 14. Portfolio experiment and resume checklist
# 1. Save real metrics and loss curves, generated samples, configuration, parameter count, corpus provenance and training duration. Do not invent scores.
# 2. Compare against the bigram baseline. Try a different embedding size, number of layers or context length, changing one variable at a time. Report compute budget and held-out evaluation, and use validation for model selection. Avoid repeatedly tuning against test.
# 3. For a stronger model, expand the corpus with verified and appropriately licensed articles, deduplicate near-identical documents, normalize taxon names, audit split leakage and increase training budget.
# 4. For reliable fact answering, independently verify the benchmark, evaluate on paraphrased questions, and consider retrieval as a clearly separate future extension.
# 5. Cite the architecture paper and Karpathy tutorial. Do not imply this is an OpenAI GPT product.
# 
# **Resume description (use after you finish):** Implemented AnimalGPT, a decoder-only Transformer from scratch in PyTorch with custom byte-level BPE tokenization, vectorized masked multi-head self-attention, residual blocks and tied embeddings. Built an animal-domain data pipeline with grouped train/validation/test splits, compared against a bigram baseline using held-out perplexity, and developed a Gradio text-generation prototype. Add QA fine-tuning and real results only after running the experiment.
