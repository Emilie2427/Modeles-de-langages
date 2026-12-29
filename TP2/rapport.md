AI was used to correct my English. 

## Question 1
Emilie Melis</br> 
environnment : source env/bin/activate<br>
Python : 3.14.4

## Question 2 and 3

![results](2_3.png)
settings: type: dict, length 5, keys: ['n_vocab', 'n_ctx', 'n_embd', 'n_head', 'n_layer']
params: type: dict, length 5, keys: ['blocks', 'b', 'g', 'wpe', 'wte']

## Question 4

![code](4.png)
According to gpt_utils.py, it is a dictionary with 5 keys:

* vocab_size
* emb_dim
* context_length
* drop_rate
* n_layers
No, settings does not have the expected format because its key names (n_vocab, n_embd, n_ctx, n_layer, n_head) differ from those expected by GPTModel.

## Question 5

### 1

It shuffles the entire dataset (frac=1) before the train/test split to avoid ordering bias. random_state=123 ensures reproducibility, so running it again produces the same shuffle.

### 2

Distribution:
ham: 3860
spam: 597
total: 4457
So it is not balanced.
Imbalance can push the model to favor the majority class (ham), yielding misleadingly high overall accuracy while missing many spam messages.

## Question 6



DataLoader is needed.
To create a DataLoader, the command is DataLoader(dataset, batch_size=16, shuffle=True).
I checked my work, and it is correct.
![check](6.png)

## Question 7

![Results](7.png) </br>
I did not reduce the training data.


## Question 8

### 1

It is a binary classification, so num_classes = 2.

### 2
![results](8_2.png)

### 3

To preserve pre-trained weights, reduce memory and compute cost, and limit overfitting and forgetting.

## Question 9

First, I used num_epochs = 1.
![num_epoch = 1](9_1.png)

I reduced the dataset:
train_df = df.iloc[:split_idx][:2000]

## Question 10

In the first attempt, the loss decreases, though not monotonically, with a peak at 3.5134 at batch 50, 1.3660 at batch 80, and 1.7019 at batch 100.

![test 2](9_2.png) </br>
In the second attempt (reduced training dataset), the loss decreases from batch 20 to 120, taking 26 minutes to run. The drop in loss shows the model starts learning, but 1 epoch is not enough to separate the minority spam class properly; multiple epochs are needed. Due to runtime and hardware constraints (no GPU; next time I will run this lab on Colab), I will not increase the number of epochs.