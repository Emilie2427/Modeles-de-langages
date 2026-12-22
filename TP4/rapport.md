> **Note : ** An AI assistant was used to format this report into Markdown and proofread/correct the English grammar and spelling.

# CSC 8614 – Language Models
## Lab 4: Retrieval-Augmented Generation (RAG)

## Exercise 1

### Question 1.a
I chose Option B (running Ollama on the school's GPU cluster) and downloaded the Mistral model. Instead of using the default port (`11434`) because it was alredy used, I configured a custom port (`11436`) :

```bash
MODEL_NAME="mistral"
export OLLAMA_PORT=11436

```

### Question 1.d

The reservation command used on the cluster is:

```bash
srun --account=csc_8614 --qos=interactive --job-name=tp4-rag --time=3:00:00 --partition=gpu --gres=gpu:1 --cpus-per-task=2 --mem=8G --pty bash

```

The assigned hostname was `starfighter-slurm-node-01-1` (instead of `arcadia-slurm-node-1`), so I added a dedicated host entry in `~/.ssh/config`:

```text
Host starfighter-node
    User USER
    HostName starfighter-slurm-node-01-1
    IdentitiesOnly yes
    IdentityFile ~/.ssh/KEY
    ServerAliveInterval 60
    ServerAliveCountMax 2
    ProxyJump tsp-client

```

### Question 1.f
![Résultat 1f](1f.png)


### Question 1.h

* Result of `curl http://127.0.0.1:PORT`:</br>![the result of curl http://127.0.0.1:PORT](1f.png)

* SSH tunnel command: </br> ![the ssh tunnel command](1h.png)

* Test run (`OLLAMA_HOST=127.0.0.1:${OLLAMA_PORT} ollama run ${MODEL_NAME} "Réponds en français : donne 3 avantages du RAG."`): </br>
![OLLAMA_HOST=127.0.0.1:${OLLAMA_PORT} ollama run ${MODEL_NAME} "Réponds en français : donne 3 avantages du RAG."](1h_2.png)



### Question 1.i & 1.j

```bash
export EMBEDDING_MODEL="qwen3-embedding:0.6b"

```
![list ollama models](1i.png)

---

## Exercise 2

### Question 2.b
![list docs](2b.png)

### Question 2.c 
![installation's check](2c.png)

### Question 2.d
![check](2.d.png)

### Question 2.e
![command](2e.png)
* **Total:** 118 emails (`head` command output shown in the screenshot above).

---

## Exercise 3

### Question 3.a & 3.b
![blanks](3a.png) </br>
As stated in the course, to avoid chunks that are either too small or too large, the chunk size should be between 500 and 1,000 characters, so I set `CHUNK_SIZE = 800`. For `CHUNK_OVERLAP`, I chose 150 characters (more than 15% of the chunk size).

### Question 3.d
![head](3d.png)

### Question 3.e
![execution command](3e.png)

---

## Exercise 4

### Question 4.b

![blanks](4b.png)

* `EMBEDDING_MODEL`: same as in `build_index.py` (`"qwen3-embedding:0.6b"`)
* `TOP_K = 5`
* `PORT = 11436`

### Question 4.c & 4.d

* For the first question about PFE topics, there is no answer in either my emails or the administrative regulations.
* For the question about validating a UE, the retrieved chunks mention UEs, so the retrieval is relevant.
* For the question about the exam date, the first retrieved chunk contains the exact answer.

Therefore, I kept my parameters unchanged. Whenever the answer exists in the corpus, it appears within the top 3 results—except for the question about UEs, where separate rules exist for FISA and FISE, which justifies keeping `TOP_K = 5`.

### Question 4.e

[command + answer](4e1.png)
[command + answer](4e2.png)

* `TOP_K = 5`

---

## Exercise 5

### Question 5.c


[command + answer](5c1.png)
[command + answer](5c2.png)
[command + answer](5c22.png)
[command + answer](5c3.png)

* **First answer (PFE):** Satisfactory (correctly detects missing information).
* **Second answer (UE validation):** Accurate, but initially generated in English instead of French. I updated `RAG_PROMPT_TEMPLATE` to enforce language consistency:
```text
- Answer in the same language as the QUESTION (French if the question is in French, English if the question is in English), concise and actionable.
- Citations in square brackets, e.g. [doc_2]

```


* **Third answer (Exam date):** Accurate and properly cited.

### Question 5.d

The out-of-corpus robustness test produced a proper abstention without hallucination:
[command + answer](5d.png)


### Question 5.e

*(See screenshots in Questions 5.c and 5.d above.)*

---

## Exercise 6

### Question 6.e
[command + answer](6e.png)

### Question 6.f

[command + answer](6f.png)
I added a new question to test the system on disciplinary councils. The result is interesting because the model answered *"what conditions must be met for a disciplinary council to take place"* rather than *"what student misconduct leads to a disciplinary council"*.

* **Question about PFE:** Score **2/2** — the system cannot answer from the corpus and explicitly states that information is insufficient.
* **Question about UE validation:** Score **2/2** — complete, accurate, and properly sourced answer.
* **Question about disciplinary councils:** Score **1/2** — incomplete answer due to missing context and ambiguity in the retrieved documents.

### Question 6.g

* **Failure Case 1 (Out-of-corpus PFE question):** At the retrieval stage, the PFE query returned unrelated documents. Updating the prompt with a strict rule forbidding invention solved the generation issue by forcing abstention (`Insufficient information.`).
* **Failure Case 2 (Disciplinary council question):** I rewrote the question to make it clearer: [new question](6g.png)

However, the generated answer confuses **applicable disciplinary sanctions** (*avertissement, blâme, mesure de responsabilisation, exclusion* `[doc_1]`) with the **actual reasons for convening a disciplinary council**. Based on the email invitation I received (`[doc_4]`), the only valid reason in the context is *"Production de faux documents administratifs ou falsification d'attestations diverses"* `[doc_4]`.
* **Proposed improvement:** Add stricter semantic rules in the `IMPORTANT RULES` section of `RAG_PROMPT_TEMPLATE` instructing the LLM not to mix distinct logical categories (such as sanctions vs. infractions) across different documents, and filter out noisy or unrelated sources.

### Question 6.h

*(See screenshots `6e.png`, `6f.png`, and `6g.png` above.)*

### Question 6.i

The RAG pipeline worked well for factual questions directly grounded in official regulations or clear emails, reliably citing `[doc_i]` sources and abstaining on out-of-corpus queries once the prompt was tightened. The main limitation encountered was the fact that the LLM occasionally conflating distinct concepts across mixed sources (e.g., mixing disciplinary sanctions with infractions). If deployed in production, the priority improvement would be cleaning and filtering emails at indexing time (removing headers and non-academic newsletters) combined with metadata filtering by `doc_type` and student track (FISE/FISA).

```

```