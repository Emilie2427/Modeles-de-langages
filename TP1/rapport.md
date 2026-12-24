Warning: English corrected by AI and formatting (including tables) done by AI.

MELIS Emilie

Command to create a virtual environment:
`python -m venv .venv`

Command to activate it:
`source .venv/bin/activate`

Command to install dependencies:
`pip install -r TP1/requirements.txt`

* Python: 3.14.4
* torch: 2.16.0+cpu
* transformers: 5.27.1
* plotly: 7.2.0
* scikit-learn: 1.10.0

## Exercise 2

### Question 2.a

The special character `Ġ` means a space before the word. So when we decode the text, we know when it is a new word or if we should concatenate it with the previous token.

![Execution ex1_tokenizer](img/2a.png)

### Question 2.b

| Token (BPE) | Decoding | Token ID | Remark |
| :--- | :--- | :---: | :--- |
| `'Art'` | `'Art'` | `8001` | |
| `'ificial'` | `'ificial'` | `9542` | Without space |
| `'Ġintelligence'` | `' intelligence'` | `4430` | Start of a new word with a space |
| `'Ġis'` | `' is'` | `318` | Start of a new word with a space |
| `'Ġmet'` | `' met'` | `1138` | Start of a new word with a space |
| `'amorph'` | `'amorph'` | `37670` | |
| `'osing'` | `'osing'` | `2752` | |
| `'Ġthe'` | `' the'` | `262` | Start of a new word with a space |
| `'Ġworld'` | `' world'` | `995` | Start of a new word with a space |
| `'!'` | `'!'` | `0` | Start of a new word with a space |

A token is the split text plus a special prefix, and the token ID is the number associated with the token.

### Question 2.c

Usual words like `world`, `the`, or `intelligence` are not split. Rare words are split into more common words and a suffix, like `artificial` which is `art` plus a suffix. Punctuation is not changed. Spaces are concatenated with the next word.

BPE is an in-between solution because it consists of splitting words into the most frequent sequences, not character by character and not word by word. A rare word is split into frequent and reusable subwords.

### Question 2.d

The 5 sub-tokens of `antidisestablishmentarianism`: `['Ġant', 'idis', 'establishment', 'arian', 'ism']`

`establishment` + suffix. It is split like this because the most common word in this word is `establishment`, and common suffixes are `ant`, `idis`, `arian`, and `ism`.

## Exercise 3

### Question 3.a

![shape](img/3a.png)

* `1024` is the number of positions learned by the model.
* `768` is the size of each embedding.
* `n_positions` is the maximum size of a sequence that the model can process at one time.

### Question 3.b

![point cloud](img/3b.png)

The point at position 0 is far away from the other points. Positions 1 to 49 form a line. We notice that the points get closer together little by little; this is because as the sentence progresses, knowing whether a word is at the 45th position rather than the 46th position changes the overall meaning much less. The vectors of these positions therefore become almost identical.

Since each vector is represented visually, this allows us to observe the continuity of the trajectory.

### Question 3.c

![point cloud](img/3c.png)

The points are closer and closer together. The change of scale brings the points closer, but the phenomenon remains the same: the point at position 0 is very far from the others.

The fact that the curve is curved is explained by the fact that if the positions were in a straight line, the vectors would become gigantic for words far along in the text. By curving into an arc, the vectors remain within a bounded zone.

## Exercise 4

### Question 4.a

Output:
```text
1 'ificial' 1.920e-05
2 ' intelligence' 1.505e-01
3 ' is' 1.955e-01
4 ' fascinating' 6.504e-04
5 '.' 1.773e-01

GPT uses Causal Decomposition: we look for the probability of the next word given the previous words.

### Question 4.b

Output:
```text
total_logp: -23.454893231391907
avg_neg_logp: 4.690978646278381
perplexity: 108.95976071072019
```

Perplexity measures the degree of "surprise" or uncertainty of the language model when facing a sequence of tokens. Here, the perplexity is very high, so the sentence is uncommon for the model.

### Question 4.c

Output:
```text
total_logp: -42.164631366729736
avg_neg_logp: 8.432926273345947
perplexity: 4595.929380140634
```

`total_logp2 < total_logp1` and `perplexity2 > perplexity1`, so the model sees very unusual things in the second situation. The syntax in the second sentence is unusual. Therefore, syntax is important for the model.

### Question 4.d

The result is between the first correct sentence and the second one. Maybe because the syntax of French is similar to the one the model has learned.

| Tested Sentence | Language / Grammaticality | Total Log-Probability | Average Neg-Log-Proba | Perplexity ($\text{PPL}$) |
| :--- | :--- | :---: | :---: | :---: |
| `"Artificial intelligence is fascinating."` | English — Correct | `-23.45` | `4.69` | **`108.96`** |
| `"Artificial fascinating intelligence is."` | English — Ungrammatical | `-42.16` | `8.43` | **`4595.93`** |
| `"L'intelligence artificielle est fascinante."` | French — Correct | `-59.48` | `5.95` | **`383.04`** |

### Question 4.e

| Rank | Predicted Token | Probability |
| :---: | :--- | :---: |
| 1 | `' a'` | `1.204e-01` (12.04%) |
| 2 | `' the'` | `5.254e-02` (5.25%) |
| 3 | `' not'` | `4.324e-02` (4.32%) |
| 4 | `' an'` | `3.092e-02` (3.09%) |
| 5 | `' now'` | `2.062e-02` (2.06%) |
| 6 | `' one'` | `1.890e-02` (1.89%) |
| 7 | `' also'` | `1.880e-02` (1.88%) |
| 8 | `' already'` | `1.716e-02` (1.72%) |
| 9 | `' becoming'` | `1.606e-02` (1.61%) |
| 10 | `' just'` | `1.422e-02` (1.42%) |

All tokens are real words in English. There is no punctuation because the model can identify punctuation and it is not in the top 10. The space is before the word.

## Exercise 5

### Question 5.a

I fixed the seed at `42`; the goal is to ensure obtaining the exact same sequences from one execution to another and to fairly compare the impact of hyperparameters on the same draw.

### Question 5.b

Output:
```text
The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley. "But we're not
```

I ran it 3 times, and it gives the same output because greedy decoding is not random; it searches for the highest score among the probability scores.

![output](img/5b.png)

### Question 5.c

* **SEED 1:**
  > The future of artificial intelligence is up in the air, and the future of artificial intelligence is now about to change. For now, we're just waiting for the technology to be perfected so that we can take it to the next level.
* **SEED 5:**
  > The future of artificial intelligence is uncertain. Although it has the potential to revolutionize the way we think, it may not be for good.
  >
  > Advertisement
  >
  > So what happens when artificial intelligence goes too far, and we get a good deal of

* **Temperature** divides the logits by $T$ before the softmax, which favors likely probabilities.
* **Top-k** restricts random sampling only to the 50 most likely tokens at each step.
* **Top-p** dynamically selects the smallest set of most likely tokens whose cumulative probability reaches 95%.

Greedy decoding generates one sequence of words, whereas sampling produces five texts depending on the seeds. Sampling repeats groups of words on trials 3 and 4, and inserts web page formatting such as the mention "Advertisement" on trial 5.

### Question 5.d

**WITHOUT penalty:**
```text
The future of artificial intelligence is bright and bright. The future of the Internet of Things, and the future of the future of the Internet of Things industry.

The future of the Internet of Things, and the future of the Internet of Things industry
```

**WITH high penalty:**
```text
The future of artificial intelligence is bright and exciting. We need a way to capture that information, but it has been very challenging for us," said James Pritchard from the University's Centre on Artificial Intelligence (CAI), who was not involved in
```

The penalty of 2.0 eliminates word loops but introduces a `"` without its matching closing quote to end the quotation.

### Question 5.e

**Temperature = 0.1:**
```text
The future of artificial intelligence is uncertain. But it is possible that we will eventually be able to build machines that can do things like read and write, and that will be a big step forward for the future of artificial intelligence.

The future of
```

**Temperature = 2.0:**
```text
The future of artificial intelligence is more uncertain," a prominent computer scientist has said, because, "you need a new type...to understand an AI."
```

A low temperature forces the model to choose the most likely words, which ensures grammatical sentences but produces predictable and repetitive text (`The future of artificial intelligence`). A high temperature increases the choice of rare words, which brings variety but causes syntax errors (`"..."`) and topic shifts.

### Question 5.f

Output:
```text
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of
```

I didn't understand the question. The code makes the best global choice and compares 5 choices.

### Question 5.g

Increasing `num_beams` slows down generation because the model must evaluate and update the number of candidate sequences in parallel at each time step instead of just one.

```text
=== num_beams=10 | temps=5.585s ===
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of
----------------------------------------
=== num_beams=20 | temps=7.497s ===
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of
----------------------------------------
```