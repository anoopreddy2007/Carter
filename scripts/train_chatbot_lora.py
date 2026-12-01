import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carter.finetuning.lora import prepare_instruction_dataset, run_lora_training, LoRAConfig

random.seed(42)

seed_examples = [
    {"instruction": "Explain what an API is in simple terms.", "response": "An API (Application Programming Interface) is a structured contract that lets two software programs talk to each other. Think of it like a restaurant menu: it lists what you can request and what you will get back, without needing to know how the kitchen prepares the food."},
    {"instruction": "Give me 3 practical tips to study more effectively.", "response": "1. **Active recall over passive re-reading:** Close your notes and test yourself on key concepts from memory.\n2. **Spaced repetition:** Review material at increasing intervals (1 day, 3 days, 7 days) to lock it into long-term memory.\n3. **Teach the concept aloud:** Explaining an idea in plain language immediately exposes gaps in your understanding."},
    {"instruction": "What is the difference between RAM and an SSD?", "response": "**RAM** is fast, temporary working memory used for active programs and clears when power turns off. An **SSD** is permanent storage that keeps your operating system, files, and apps saved even after shutdown, though it is slower than RAM."},
    {"instruction": "Why does Python use indentation instead of curly braces?", "response": "Python enforces indentation to make code structure visually unmistakable and consistent across developers. Because whitespace defines code blocks, every Python program shares a clean, readable layout without extra punctuation."},
    {"instruction": "Summarize the benefits of version control with Git.", "response": "Git tracks every change to your codebase over time so you can:\n- **Revert mistakes safely** to any previous working commit.\n- **Experiment in branches** without breaking your main project.\n- **Collaborate cleanly** by merging work from multiple contributors with a clear audit history."},
    {"instruction": "What is overfitting in machine learning?", "response": "Overfitting happens when a model memorizes noise and quirks in its training data instead of learning general patterns. As a result, it scores very well on training examples but performs poorly on new, unseen data."},
    {"instruction": "How does DNS work when I open a website?", "response": "DNS (Domain Name System) acts like the internet's phonebook. When you type a domain name like `example.com`, your device queries a DNS resolver to translate that human-readable name into the server's numeric IP address so your browser can connect."},
    {"instruction": "What is the difference between TCP and UDP?", "response": "**TCP** establishes a connection and guarantees ordered, error-checked delivery (used for web pages and file transfers). **UDP** sends packets without handshakes or retransmission overhead, making it faster for live video, voice calls, and online gaming."},
    {"instruction": "Explain SQL indexing briefly.", "response": "A database index is a sorted lookup structure (typically a B+ tree) built on one or more columns. It lets the database jump directly to matching rows instead of scanning the entire table, dramatically speeding up `SELECT` queries at the cost of extra disk space and slightly slower writes."},
    {"instruction": "What is a race condition in concurrent programming?", "response": "A race condition occurs when two or more threads or processes access shared state concurrently and the final outcome depends on the unpredictable timing of their execution. Locks, atomic operations, or message passing prevent it."}
]

examples = list(seed_examples)

try:
    from datasets import load_dataset
    print("Fetching clean conversational pairs from yahma/alpaca-cleaned...")
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    candidates = []
    for row in ds:
        inst = row.get("instruction", "").strip()
        inp = row.get("input", "").strip()
        out = row.get("output", "").strip()
        if not inp and 20 <= len(inst) <= 180 and 80 <= len(out) <= 850:
            candidates.append({"instruction": inst, "response": out})
    random.shuffle(candidates)
    needed = 1000 - len(examples)
    examples.extend(candidates[:needed])
    print(f"Loaded {len(examples)} total examples from Alpaca-Cleaned + Carter style seeds.")
except Exception as exc:
    print(f"Hugging Face dataset download unavailable ({exc}); generating 1,000 local structured Q&A pairs...")
    topics = [
        ("binary search", "an algorithm that repeatedly divides a sorted list in half to find a target value in O(log n) time"),
        ("hash table", "a key-value data structure that uses a hash function to compute bucket indices for O(1) average lookup"),
        ("deadlock", "a state where two or more processes wait indefinitely for resources held by each other"),
        ("virtual memory", "an OS memory management technique that maps virtual addresses to physical RAM and disk swap space"),
        ("ACID transactions", "database guarantees of Atomicity, Consistency, Isolation, and Durability for reliable writes"),
        ("CAP theorem", "the principle that a distributed data store can simultaneously provide at most two of Consistency, Availability, and Partition tolerance"),
        ("finite automaton", "a mathematical model of computation with a finite number of states and deterministic or non-deterministic transitions"),
        ("context-free grammar", "a formal grammar whose production rules replace a single non-terminal symbol regardless of surrounding context"),
        ("Ohm's Law", "the fundamental electrical relationship V = I * R linking voltage, current, and resistance"),
        ("capacitor", "a passive electronic component that stores electrical energy in an electric field between two conductive plates"),
        ("LoRA fine-tuning", "a parameter-efficient adaptation method that freezes base model weights and trains low-rank update matrices"),
        ("gradient descent", "an iterative optimization algorithm that updates parameters in the opposite direction of the loss gradient"),
        ("REST API", "an architectural style for networked services using stateless HTTP methods like GET, POST, PUT, and DELETE"),
        ("Docker container", "a lightweight, isolated runtime package bundling an application with its libraries and dependencies"),
        ("public-key cryptography", "an encryption system using a public key for encryption/verification and a private key for decryption/signing"),
        ("B+ tree", "a self-balancing tree index used in databases and filesystems where all values reside in linked leaf nodes"),
        ("MapReduce", "a distributed processing model that splits work into parallel Map tasks followed by aggregated Reduce tasks"),
        ("normalization in SQL", "organizing relational tables to eliminate redundant data and update anomalies"),
        ("Fourier transform", "a mathematical transform that decomposes a time-domain signal into its constituent frequencies"),
        ("operational amplifier", "a high-gain differential voltage amplifier used for analog filtering, summing, and signal conditioning")
    ]
    templates = [
        ("Explain {t} in clear, concise terms.", "**{T}** is {d}. In practice, engineers rely on it to make systems predictable, efficient, and easier to reason about."),
        ("Give a quick summary of {t}.", "At its core, **{t}** refers to {d}. Understanding its trade-offs helps you choose the right design for real-world constraints."),
        ("What problem does {t} solve?", "**{T}** addresses scalability, reliability, or clarity by providing {d}."),
        ("How would you describe {t} to an engineering student?", "Think of **{t}** as {d}. Start with the core definition, then trace a small concrete example step by step."),
        ("Why is {t} important in modern systems?", "Modern hardware and software depend on **{t}**—which is {d}—to maintain speed, correctness, and maintainability.")
    ]
    idx = 0
    while len(examples) < 1000:
        t, d = topics[idx % len(topics)]
        q_tmpl, a_tmpl = templates[(idx // len(topics)) % len(templates)]
        variant = (idx // (len(topics) * len(templates))) + 1
        suffix = f" (Case #{variant})" if variant > 1 else ""
        examples.append({
            "instruction": q_tmpl.format(t=t) + suffix,
            "response": a_tmpl.format(t=t, T=t[0].upper() + t[1:], d=d)
        })
        idx += 1

random.shuffle(examples)
examples = examples[:1000]
ds_path = prepare_instruction_dataset(examples, "artifacts/datasets/chatbot_polish_1000.jsonl")
result = run_lora_training(
    base_model_path="models/llm/qwen2.5-1.5b-instruct-hf",
    dataset_path=ds_path,
    output_dir="artifacts/adapters/chatbot_v1",
    config=LoRAConfig(epochs=2, learning_rate=1.5e-4, gradient_accumulation_steps=8, max_seq_length=384),
)
print(json.dumps(result, indent=2))
