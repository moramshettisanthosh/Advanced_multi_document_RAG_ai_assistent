# 20 Predefined domain-specific test queries for evaluating the AI/ML RAG Assistant.
# Each entry includes:
# - query: The test question
# - ground_truth_doc: The exact paper title that contains the answer
# - reference_answer: The expected ideal answer for semantic similarity checks

SAMPLE_QUERIES = [
    {
        "id": 1,
        "query": "What are the scaling laws for cross-entropy loss in autoregressive language models?",
        "ground_truth_doc": "Scaling Laws for Autoregressive Large Language Models",
        "reference_answer": "Language model performance on cross-entropy loss scales as a power-law with parameter count, dataset size, and compute budget. Exponents are alpha_N = 0.076 for parameters and alpha_C = 0.054 for compute. The loss is minimally affected by network width or depth compared to scaling overall factors."
    },
    {
        "id": 2,
        "query": "How does Low-Rank Adaptation (LoRA) reduce the number of trainable parameters in large language models?",
        "ground_truth_doc": "LoRA: Low-Rank Adaptation of Large Language Models",
        "reference_answer": "LoRA freezes the pre-trained model weights W_0 (R^{d x k}) and injects trainable rank decomposition matrices. The update is represented as W_0 + B * A, where B is in R^{d x r} and A is in R^{r x k} with rank r << min(d, k). This reduces trainable parameters by 10,000 times compared to full fine-tuning."
    },
    {
        "id": 3,
        "query": "What parameters and quantization formats does QLoRA introduce to save memory?",
        "ground_truth_doc": "QLoRA: Efficient Finetuning of Quantized LLMs",
        "reference_answer": "QLoRA introduces 4-bit NormalFloat (NF4) data type, Double Quantization (which quantizes the quantization constants, saving 0.37 bits/parameter), and Paged Optimizers to manage memory spikes. This allows backpropagating gradients through a frozen, 4-bit quantized model into LoRA weights."
    },
    {
        "id": 4,
        "query": "Explain the objective function and advantages of Direct Preference Optimization (DPO) over RLHF.",
        "ground_truth_doc": "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
        "reference_answer": "DPO optimizes the policy directly using a binary cross-entropy loss: L_DPO(theta) = -E_{(x, y_w, y_l)} [ log sigmoid( beta * log (pi_theta(y_w | x) / pi_ref(y_w | x)) - beta * log (pi_theta(y_l | x) / pi_ref(y_l | x)) ) ]. The advantage of DPO is that it aligns language models to human preferences directly without training a separate reward model or using reinforcement learning, making it more stable and computationally efficient than standard PPO-based RLHF."
    },
    {
        "id": 5,
        "query": "How does Retrieval-Augmented Generation (RAG) combine parametric and non-parametric memory?",
        "ground_truth_doc": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "reference_answer": "RAG models combine pre-trained parametric memory (represented by a sequence-to-sequence model like BART) with non-parametric memory (represented by a dense vector index of Wikipedia accessed via Dense Passage Retrieval). The model retrieves relevant passages, combining them with the query, and generates grounded outputs."
    },
    {
        "id": 6,
        "query": "What formula is used to calculate self-attention in the Transformer architecture?",
        "ground_truth_doc": "Attention Is All You Need",
        "reference_answer": "The self-attention calculation in the Transformer architecture is: Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) ) * V, where Q, K, and V represent the query, key, and value matrices, and d_k is the dimension of the keys."
    },
    {
        "id": 7,
        "query": "What are the two pre-training objectives used by BERT?",
        "ground_truth_doc": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "reference_answer": "BERT uses two pre-training objectives: Masked Language Modeling (MLM), where 15% of the input tokens are randomly masked to predict them bidirectionally, and Next Sentence Prediction (NSP), which trains the model to predict whether a second sentence logically follows the first sentence."
    },
    {
        "id": 8,
        "query": "Explain the residual learning formulation and identity mapping in ResNet.",
        "ground_truth_doc": "Deep Residual Learning for Image Recognition",
        "reference_answer": "Instead of fitting a stacked mapping H(x), ResNet reformulates the layers to approximate F(x) = H(x) - x, yielding the residual mapping F(x) + x. This is realized by shortcut connections that perform identity mappings, transferring the input x directly to the output without adding parameters, easing training and preventing vanishing gradients."
    },
    {
        "id": 9,
        "query": "What is the minimax objective function of Generative Adversarial Networks (GANs)?",
        "ground_truth_doc": "Generative Adversarial Nets",
        "reference_answer": "The minimax game is defined by the value function V(D, G): min_G max_D V(D, G) = E_{x~p_data}[log D(x)] + E_{z~p_z}[log(1 - D(G(z)))]. Here, the discriminator D tries to maximize the probability of correctly identifying real vs synthetic samples, while the generator G tries to minimize the probability that D identifies its outputs as fake."
    },
    {
        "id": 10,
        "query": "How does the forward and reverse process work in Denoising Diffusion Probabilistic Models (DDPM)?",
        "ground_truth_doc": "Denoising Diffusion Probabilistic Models",
        "reference_answer": "The forward diffusion process q(x_t | x_{t-1}) systematically adds Gaussian noise to the data over T steps according to a variance schedule. The reverse process p_theta(x_{t-1} | x_t) is a parameterized Gaussian transition process trained using a U-Net architecture to reconstruct the original data by predicting and removing the added noise at each step."
    },
    {
        "id": 11,
        "query": "Explain how Adam optimizer updates parameters using bias-corrected moments.",
        "ground_truth_doc": "Adam: A Method for Stochastic Optimization",
        "reference_answer": "Adam tracks exponential moving averages of the gradient m_t (1st moment) and the squared gradient v_t (2nd moment) with decay rates beta_1 and beta_2. Since these are initialized at zero, bias corrections are calculated: hat{m}_t = m_t / (1 - beta_1^t) and hat{v}_t = v_t / (1 - beta_2^t). The parameters are updated as: theta_t = theta_{t-1} - alpha * hat{m}_t / (sqrt(hat{v}_t) + epsilon)."
    },
    {
        "id": 12,
        "query": "Write the layer-wise propagation rule of Graph Convolutional Networks (GCN) and define its variables.",
        "ground_truth_doc": "Graph Convolutional Networks for Semi-Supervised Classification",
        "reference_answer": "The propagation rule is: H^{(l+1)} = sigma( tilde{D}^{-1/2} * tilde{A} * tilde{D}^{-1/2} * H^{(l)} * W^{(l)} ), where tilde{A} = A + I_N is the graph adjacency matrix with added self-connections, tilde{D} is the diagonal degree matrix of tilde{A}, H^{(l)} represents the activation matrix in layer l, W^{(l)} is a trainable weight matrix, and sigma is an activation function like ReLU."
    },
    {
        "id": 13,
        "query": "What audio preprocessing representation and tasks are used in Whisper for speech recognition?",
        "ground_truth_doc": "Whisper: Robust Speech Recognition via Large-Scale Weak Supervision",
        "reference_answer": "Whisper represents audio as 80-channel log-magnitude Mel-spectrograms computed over 30-second segments. The model is trained on multiple tasks including multilingual speech transcription, translation to English, voice activity detection, and token timestamp alignment."
    },
    {
        "id": 14,
        "query": "How does the Vision Transformer (ViT) process image patches as sequences?",
        "ground_truth_doc": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
        "reference_answer": "ViT splits an input image into a grid of patches (e.g. 16x16 pixels), flattens each patch, and projects them linearly into D dimensions. Standard learnable position embeddings are added to the patch projections, and a classification token is prepended. The sequence of patch vectors is then passed through a standard Transformer encoder."
    },
    {
        "id": 15,
        "query": "Explain how FlashAttention uses SRAM and tiling to optimize memory reads and writes.",
        "ground_truth_doc": "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
        "reference_answer": "FlashAttention splits the input query, key, and value matrices into blocks and loads them from High Bandwidth Memory (HBM) into fast GPU SRAM. It computes the attention matrix and updates the softmax normalization constants incrementally using a tiling mechanism, avoiding the need to materialize the huge intermediate N x N attention matrix back to slow HBM."
    },
    {
        "id": 16,
        "query": "What is the training objective and data size of Contrastive Language-Image Pretraining (CLIP)?",
        "ground_truth_doc": "CLIP: Learning Transferable Visual Models From Natural Language Supervision",
        "reference_answer": "CLIP is trained to predict which caption corresponds to which image within a batch using a symmetric contrastive loss (InfoNCE) over a massive dataset of 400 million image-text pairs. It maximizes the cosine similarity of true image-text pairs while minimizing it for incorrect combinations."
    },
    {
        "id": 17,
        "query": "How does Retrieval-Augmented Dual-Encoder (RADE) improve fact verification?",
        "ground_truth_doc": "Retrieval-Augmented Dual-Encoder (RADE) for Fact Verification",
        "reference_answer": "RADE improves fact verification by integrating dual-encoder representations with dynamic context. It optimizes retrieval for short, complex fact claims by introducing a cross-attention layer over query and document representations, and runs a hard-negative mining loop using predictions from intermediate models to refine the semantic space."
    },
    {
        "id": 18,
        "query": "What is the self-correction mechanism in RAG and its effect on hallucinations?",
        "ground_truth_doc": "Self-Correction in RAG: Mitigating Hallucinations in Multi-Document Synthesis",
        "reference_answer": "The self-correction mechanism in RAG uses a feedback loop. A checker prompt evaluates the synthesized response against the retrieved context snippets, labeling claims as grounded, unsupported, or contradictory. An LLM corrector module then regenerates sentences that are unsupported, which reduces hallucinations by 42% on BioASQ."
    },
    {
        "id": 19,
        "query": "Explain the training recipe of Retrieval Augmented Fine-Tuning (RAFT) and the role of oracle and distractor documents.",
        "ground_truth_doc": "RAFT: Retrieval Augmented Fine-Tuning for Domain-Specific Question Answering",
        "reference_answer": "RAFT trains an LLM by presenting a query with a set of P documents: 1 oracle document containing the answer, and P-1 distractor documents. The model is trained to generate a detailed chain-of-thought answer citing the oracle document while learning to completely ignore the distractor documents, preparing it to handle noisy contexts at inference time."
    },
    {
        "id": 20,
        "query": "Describe the late interaction architecture and MaxSim operator in ColBERT.",
        "ground_truth_doc": "ColBERT: Efficient and Effective Late Interaction over BERT for Information Retrieval",
        "reference_answer": "ColBERT's late interaction architecture keeps query and document representations separate until late in the retrieval process. It computes the relevance score as the sum of maximum cosine similarities between query token vectors and document token vectors (the MaxSim operator). This preserves fine-grained token-level matching while keeping query execution times sub-10ms."
    }
]
