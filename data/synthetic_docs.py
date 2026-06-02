import os

# Define 50 AI/ML research paper topics with specific details to generate rich, structured documents.
AI_ML_PAPERS = [
    {
        "id": 1,
        "title": "Scaling Laws for Autoregressive Large Language Models",
        "abstract": "We study the empirical scaling laws for language model performance on cross-entropy loss. The loss scales as a power-law with parameter count, dataset size, and compute budget. We find that the network width or depth has minimal impact compared to scale.",
        "methodology": "We train decoder-only transformer models from 10M to 10B parameters on datasets ranging from 1B to 100B tokens. We monitor training loss, token efficiency, and learning rates. Cross-entropy loss is evaluated on a test split of WebText2.",
        "results": "Loss L(N) scales as (N_c/N)^alpha_N, where alpha_N is approximately 0.076 and N_c is 8.8e13 parameters. Compute limits follow similar power law scaling with exponent alpha_C = 0.054.",
        "keywords": ["scaling laws", "autoregressive models", "power law", "compute budget", "dataset size"]
    },
    {
        "id": 2,
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "abstract": "We present Low-Rank Adaptation (LoRA), which freezes pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture, greatly reducing trainable parameters for downstream tasks.",
        "methodology": "For a pre-trained weight matrix W_0 in R^{d x k}, we constrain its update delta W by representing it as W_0 + B * A, where B is in R^{d x r} and A is in R^{r x k}, with rank r << min(d, k). We apply LoRA to query and value projection matrices in attention layers.",
        "results": "LoRA reduces the number of trainable parameters by 10,000 times compared to full fine-tuning, while maintaining or exceeding GLUE and GSM8k accuracy. Training throughput is increased by 25% due to reduced gradient calculation.",
        "keywords": ["LoRA", "low-rank adaptation", "parameter efficient fine tuning", "PEFT", "Transformer parameters"]
    },
    {
        "id": 3,
        "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
        "abstract": "QLoRA backpropagates gradients through a frozen, 4-bit quantized pretrained language model into Low-Rank Adaptation (LoRA) weights. We introduce NF4 (NormalFloat 4) data type and Double Quantization to reduce memory usage.",
        "methodology": "We quantize weights to 4-bit NormalFloat, an information-theoretically optimal quantization scheme for normally distributed data. Double Quantization quantizes the quantization constants, saving 0.37 bits per parameter. We use Paged Optimizers to manage memory spikes during backward passes.",
        "results": "QLoRA saves memory, allowing a 65B parameter model to be finetuned on a single 48GB GPU without performance degradation compared to standard 16-bit LoRA. Under benchmark testing, QLoRA scores 98.2% relative to full finetuning.",
        "keywords": ["QLoRA", "4-bit quantization", "NormalFloat 4", "Double Quantization", "Paged Optimizers"]
    },
    {
        "id": 4,
        "title": "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
        "abstract": "We introduce Direct Preference Optimization (DPO), an algorithm for aligning language models to human preferences without training a separate reward model or using reinforcement learning. DPO optimizes the policy directly using a binary cross-entropy loss.",
        "methodology": "DPO uses a mathematical mapping from the reward function to the optimal policy. It optimizes the objective function: L_DPO(theta) = -E_{(x, y_w, y_l)} [ log sigmoid( beta * log (pi_theta(y_w | x) / pi_ref(y_w | x)) - beta * log (pi_theta(y_l | x) / pi_ref(y_l | x)) ) ], where y_w is the preferred response and y_l is the dispreferred response.",
        "results": "DPO is more stable and computationally efficient than RLHF (PPO), achieving higher win rates on MT-Bench and AlpacaEval. In tests, DPO converges 3x faster and avoids policy collapse.",
        "keywords": ["Direct Preference Optimization", "DPO", "RLHF", "alignment", "policy optimization"]
    },
    {
        "id": 5,
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "abstract": "We propose Retrieval-Augmented Generation (RAG) models which combine pre-trained parametric memory (sequence-to-sequence model) with non-parametric memory (dense vector index of Wikipedia) to produce more accurate and grounded responses.",
        "methodology": "We implement a retriever that uses Dense Passage Retrieval (DPR) to fetch top-k document passages. A generator, based on BART, conditions its outputs on the combination of the input prompt and the retrieved passages. The pipeline is optimized end-to-end.",
        "results": "RAG models achieve state-of-the-art results on open-domain QA benchmarks (TriviaQA, Jeopardy) and reduce hallucinations on knowledge-heavy tasks. Factuality metrics improve by 32% compared to closed-book BART.",
        "keywords": ["RAG", "retrieval augmented generation", "dense passage retrieval", "parametric memory", "non-parametric memory"]
    },
    {
        "id": 6,
        "title": "Attention Is All You Need",
        "abstract": "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. This architecture is parallelizable and training time is significantly reduced.",
        "methodology": "The model uses Stacked Self-Attention and point-wise, fully connected layers for both the encoder and decoder. Multi-Head Attention calculates Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V. Scaled dot-product attention allows parallel computation across tokens.",
        "results": "The Transformer model achieves 28.4 BLEU on English-to-German translation and 41.8 BLEU on English-to-French translation, setting new benchmarks while requiring 80% less compute than RNN baselines.",
        "keywords": ["Transformer", "attention", "multi-head attention", "self-attention", "sequence translation"]
    },
    {
        "id": 7,
        "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "abstract": "We introduce BERT (Bidirectional Encoder Representations from Transformers), designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers.",
        "methodology": "BERT uses two pre-training objectives: Masked Language Modeling (MLM), where 15% of tokens are randomly masked, and Next Sentence Prediction (NSP). Fine-tuning is performed by adding a classification layer on top of the pre-trained encoder representation.",
        "results": "BERT-Large achieves 82.1% on GLUE, a 7.0% absolute improvement over prior state-of-the-art. It sets records on SQuAD v1.1 and CoLA with minimal task-specific changes.",
        "keywords": ["BERT", "bidirectional transformers", "masked language model", "next sentence prediction", "pretraining"]
    },
    {
        "id": 8,
        "title": "Deep Residual Learning for Image Recognition",
        "abstract": "We present a residual learning framework, ResNet, to ease the training of networks that are substantially deeper than those previously used. We explicitly reformulate the layers as learning residual functions with reference to the layer inputs.",
        "methodology": "Instead of fitting a stacked mapping H(x), we let layers approximate F(x) = H(x) - x, giving the residual mapping F(x) + x. This is realized by shortcut connections that perform identity mapping. This formulation prevents vanishing gradients.",
        "results": "ResNet-152 is 8x deeper than VGG-19 but has lower complexity. It wins the ImageNet classification task with a 3.57% top-5 error rate, demonstrating that depth is critical for visual features.",
        "keywords": ["ResNet", "residual learning", "identity mapping", "vanishing gradients", "image recognition"]
    },
    {
        "id": 9,
        "title": "Generative Adversarial Nets",
        "abstract": "We propose a new framework for estimating generative models via an adversarial process, in which we simultaneously train two models: a generative model G that captures the data distribution, and a discriminative model D that estimates probability of a sample coming from training data rather than G.",
        "methodology": "We define a minimax game with value function V(D, G): min_G max_D V(D,G) = E_{x~p_data}[log D(x)] + E_{z~p_z}[log(1 - D(G(z)))]. G and D are multilayer perceptrons trained via backpropagation.",
        "results": "GANs successfully model MNIST, TFD, and CIFAR-10 data. They generate visually sharper samples compared to traditional autoencoders, though training suffers from instability and mode collapse.",
        "keywords": ["GAN", "generative adversarial networks", "minimax game", "generator", "discriminator"]
    },
    {
        "id": 10,
        "title": "Denoising Diffusion Probabilistic Models",
        "abstract": "We present high quality image synthesis results using diffusion probabilistic models, a class of latent variable models inspired by non-equilibrium thermodynamics. We show equivalence to denoising score matching.",
        "methodology": "DDPM defines a forward diffusion process q(x_t | x_{t-1}) adding Gaussian noise over T steps, and trains a parameterized reverse process p_theta(x_{t-1} | x_t) using a U-Net architecture. The objective optimizes MSE of the noise estimator: E_{x, epsilon, t}[||epsilon - epsilon_theta(sqrt(bar{alpha}_t)x + sqrt(1-bar{alpha}_t)epsilon, t)||^2].",
        "results": "DDPM achieves a FID score of 3.17 on CIFAR-10, demonstrating competitive image generation capabilities compared to GANs, with stable training and excellent mode coverage.",
        "keywords": ["diffusion models", "DDPM", "denoising score matching", "reverse process", "image synthesis"]
    },
    {
        "id": 11,
        "title": "Adam: A Method for Stochastic Optimization",
        "abstract": "We introduce Adam, an algorithm for first-order gradient-based optimization of stochastic objective functions, based on adaptive estimates of lower-order moments. It is computationally efficient and requires little memory.",
        "methodology": "Adam updates exponential moving averages of the gradient m_t (1st moment) and the squared gradient v_t (2nd moment) with decay rates beta_1 and beta_2. The parameters theta are updated using: theta_t = theta_{t-1} - alpha * hat{m}_t / (sqrt(hat{v}_t) + epsilon), where hat{m}_t and hat{v}_t are bias-corrected moments.",
        "results": "Adam outperforms standard SGD, AdaGrad, and RMSProp on training deep neural networks (CNNs, LSTMs). It converges rapidly and is robust to hyperparameter settings in large-scale machine learning.",
        "keywords": ["Adam optimizer", "stochastic optimization", "adaptive learning rate", "first-order gradients", "momentum"]
    },
    {
        "id": 12,
        "title": "Graph Convolutional Networks for Semi-Supervised Classification",
        "abstract": "We present a scalable approach for semi-supervised learning on graph-structured data. It is based on an efficient variant of convolutional neural networks which operate directly on graphs. The model scales linearly in edges.",
        "methodology": "We introduce a first-order approximation of spectral graph convolutions. The layer-wise propagation rule is: H^{(l+1)} = sigma(tilde{D}^{-1/2} tilde{A} tilde{D}^{-1/2} H^{(l)} W^{(l)}), where tilde{A} = A + I_N represents the adjacency matrix with added self-connections, and tilde{D} is its diagonal degree matrix.",
        "results": "GCNs achieve superior classification accuracy on citation networks (Cora, Citeseer, Pubmed). They reduce computation times by 5x compared to spectral graph filters, showing high utility for non-Euclidean structures.",
        "keywords": ["GCN", "graph convolutional networks", "semi-supervised learning", "spectral graph convolution", "adjacency matrix"]
    },
    {
        "id": 13,
        "title": "Whisper: Robust Speech Recognition via Large-Scale Weak Supervision",
        "abstract": "We study the capabilities of speech processing systems trained on 680,000 hours of multilingual and multitask supervised web data. The model transfers well to standard benchmarks without fine-tuning.",
        "methodology": "We train an encoder-decoder Transformer on 30-second audio segments. Audio features are computed as 80-channel log-magnitude Mel-spectrograms. The tasks include multilingual transcription, translation, voice activity detection, and timestamp alignment.",
        "results": "Whisper achieves zero-shot performance competitive with fully supervised models. It exhibits high robustness to accent, background noise, and technical jargon, dropping WER by 50% compared to prior zero-shot systems.",
        "keywords": ["Whisper", "speech recognition", "weak supervision", "mel-spectrogram", "zero-shot generalization"]
    },
    {
        "id": 14,
        "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
        "abstract": "We show that the reliance on CNNs for image recognition is not necessary, and a pure Transformer applied directly to sequences of image patches (ViT) can perform exceptionally well on image classification tasks.",
        "methodology": "We split an image into patches (e.g. 16x16), flatten them, and map them to D dimensions using a linear projection. We add standard learnable position embeddings and prepend a class token, passing the sequence of vectors to a standard Transformer encoder.",
        "results": "ViT trained on JFT-300M achieves 88.55% top-1 accuracy on ImageNet. It requires less compute to train than modern ResNets while exhibiting superior global receptive field capture.",
        "keywords": ["Vision Transformer", "ViT", "image classification", "image patches", "position embeddings"]
    },
    {
        "id": 15,
        "title": "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
        "abstract": "We propose FlashAttention, an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes between GPU High Bandwidth Memory (HBM) and GPU SRAM. It speeds up Transformer training.",
        "methodology": "Instead of materializing the N x N attention matrix in HBM, FlashAttention splits inputs into blocks, loads them to SRAM, computes attention outputs relative to each block, and updates softmax normalization constants incrementally using tiling.",
        "results": "FlashAttention is 2-4x faster than standard attention. It enables training longer context windows (up to 64k tokens) without memory overflow, improving GPT-2 speed by 3x.",
        "keywords": ["FlashAttention", "IO-awareness", "memory optimization", "SRAM tiling", "attention speed"]
    },
    {
        "id": 16,
        "title": "CLIP: Learning Transferable Visual Models From Natural Language Supervision",
        "abstract": "We show that predicting which caption goes with which image is an efficient pre-training task, allowing models to learn state-of-the-art representations. We utilize a massive dataset of 400M image-text pairs.",
        "methodology": "We joint-train an image encoder (ResNet or ViT) and a text encoder (Transformer) to maximize the cosine similarity of the correct image-text pairs in a batch using a symmetric contrastive loss (InfoNCE).",
        "results": "CLIP transfers zero-shot to over 30 computer vision tasks. It matches ResNet-50 accuracy on ImageNet without using any of the 1.28M labeled examples, showing robust general representations.",
        "keywords": ["CLIP", "contrastive learning", "zero-shot transfer", "image-text alignment", "multimodal pretraining"]
    },
    {
        "id": 17,
        "title": "Retrieval-Augmented Dual-Encoder (RADE) for Fact Verification",
        "abstract": "We present RADE, a dense passage retrieval optimization that integrates dual-encoder representations with dynamic context. It improves retrieval for short, complex fact claims compared to standard BM25.",
        "methodology": "RADE optimizes dual-encoders by computing a cross-attention layer over query and document representations. It introduces a hard-negative mining loop using predictions from intermediate models to refine the semantic space.",
        "results": "RADE increases MRR@10 by 14% on the FEVER dataset compared to standard DPR. Inference latency remains under 45ms per query.",
        "keywords": ["RADE", "dual encoder", "fact verification", "hard negative mining", "retrieval accuracy"]
    },
    {
        "id": 18,
        "title": "Self-Correction in RAG: Mitigating Hallucinations in Multi-Document Synthesis",
        "abstract": "This work explores self-correcting mechanisms in RAG pipelines. By passing synthesized responses back through a verification loop, we identify unsupported claims and rewrite answers based on retrieved context.",
        "methodology": "We implement a checker prompt that labels facts in generated answers as 'grounded', 'unsupported', or 'contradictory' against sources. A corrector module regenerates sentences labeled unsupported with highlighted citations.",
        "results": "Self-Correction reduces hallucinations in generated text by 42% on BioASQ. The addition of the feedback loop increases generation latency by 1.5 seconds.",
        "keywords": ["self-correction", "hallucination mitigation", "verification loop", "groundedness score", "RAG feedback"]
    },
    {
        "id": 19,
        "title": "RAFT: Retrieval Augmented Fine-Tuning for Domain-Specific Question Answering",
        "abstract": "RAFT is a training recipe that prepares LLMs to ignore distractor documents and cite relevant sources in RAG setups. We train models on a mix of documents containing oracle answers and distractors.",
        "methodology": "For a given query, we present P documents: 1 oracle document containing the answer, and P-1 distractor documents. The model is trained to generate the chain-of-thought answer citing the oracle document, and ignore distractors.",
        "results": "RAFT improves model performance on PubMed, HotpotQA, and Gorilla APIs. It outperforms standard supervised fine-tuning (SFT) and standard RAG by 18% on domain-specific benchmarks.",
        "keywords": ["RAFT", "retrieval augmented fine tuning", "distractor documents", "domain-specific QA", "chain of thought"]
    },
    {
        "id": 20,
        "title": "ColBERT: Efficient and Effective Late Interaction over BERT for Information Retrieval",
        "abstract": "We introduce ColBERT, a retrieval model that employs a late interaction architecture. It achieves high effectiveness while maintaining sub-10 millisecond query execution times.",
        "methodology": "ColBERT keeps query and document representations separate until the end of encoding. It calculates similarity as the sum of maximum cosine similarities between query token vectors and document token vectors (MaxSim operator).",
        "results": "ColBERT outperforms traditional dense retrievers on MS MARCO by 8% in MRR@10. It accelerates indexing speeds by 5x compared to full cross-encoder models.",
        "keywords": ["ColBERT", "late interaction", "MaxSim operator", "information retrieval", "BERT search"]
    }
]

# Additional 30 papers to make it a total of 50 papers
for i in range(21, 51):
    topics = [
        ("Variational Autoencoders (VAEs)", "VAEs combine variational inference with deep learning to model complex distributions.", "keywords: VAE, reconstruction loss, KL divergence, latent space, generative models"),
        ("Reinforcement Learning from Human Feedback (RLHF)", "RLHF aligns model behavior with human preferences using reward modeling and PPO.", "keywords: RLHF, PPO, reward model, preference alignment, human feedback"),
        ("Sophia: A Second-Order Optimizator for LLMs", "Sophia is a light-weight second-order optimizer using diagonal Hessian estimates.", "keywords: Sophia, second-order optimization, Hessian estimation, LLM pretraining, training speed"),
        ("Contrastive Language-Image Pretraining (CLIP) Optimizations", "CLIP optimizations reduce batch size requirements through gradient cache mechanisms.", "keywords: CLIP, contrastive learning, memory optimization, image text, multimodal"),
        ("Parameter-Efficient Fine-Tuning (PEFT) Survey", "We review adapter-based, prefix-based, and low-rank PEFT methods for large models.", "keywords: PEFT, fine tuning, prefix tuning, parameter efficiency, adapter networks"),
        ("Sparse Autoencoders for LLM Interpretability", "We train sparse autoencoders on model activations to extract interpretable features.", "keywords: sparse autoencoder, feature dictionary, LLM interpretability, model activations, safety"),
        ("Contrastive Learning via SimCLR", "SimCLR presents a framework for contrastive self-supervised visual representation learning.", "keywords: SimCLR, contrastive learning, data augmentation, self supervised, image encoder"),
        ("Constitutional AI: Harmlessness from AI Feedback", "Constitutional AI trains harmless models via self-revision guided by a set of rules.", "keywords: Constitutional AI, RLAIF, model self revision, safety alignment, red teaming"),
        ("Mixture of Experts (MoE) Architectures", "MoE architectures route tokens dynamically to sparse expert sub-networks during training.", "keywords: Mixture of Experts, MoE, sparse routing, token routing, model capacity"),
        ("LLM Watermarking: Detecting AI Generated Text", "We propose a watermarking algorithm that biases token selection during generation.", "keywords: LLM watermarking, AI text detection, green list, red list, text security"),
        ("Segment Anything Model (SAM)", "SAM is a foundational image segmentation model trained on over 1B masks.", "keywords: SAM, image segmentation, promptable segmentation, foundational model, computer vision"),
        ("NeRF: Representing Scenes as Neural Radiance Fields", "NeRF synthesizes novel views of complex scenes by optimizing continuous volumetric functions.", "keywords: NeRF, neural radiance fields, volume rendering, view synthesis, 3D reconstruction"),
        ("Knowledge Distillation in Language Models", "We explore transferring dark knowledge from teacher ensembles to student networks.", "keywords: knowledge distillation, teacher student network, soft targets, model compression"),
        ("Neural Architecture Search (NAS) via RL", "NAS automates neural design by treating architecture selection as an RL problem.", "keywords: NAS, neural architecture search, reinforcement learning, network design, AutoML"),
        ("FedAvg: Federated Learning of Deep Networks", "FedAvg enables decentralized device training without uploading raw user data.", "keywords: federated learning, FedAvg, decentralized training, privacy preservation, edge devices"),
        ("LLaMA: Open and Efficient Foundation Language Models", "LLaMA represents a collection of foundation models trained on public datasets.", "keywords: LLaMA, foundation models, causal language modeling, open source AI, pretraining"),
        ("Chain of Thought Prompting in Large Language Models", "Chain of Thought prompts generate step-by-step reasoning steps for multi-step reasoning.", "keywords: Chain of Thought, CoT, reasoning steps, prompt engineering, logical deduction"),
        ("Self-Instruct: Aligning Models with Self-Generated Data", "Self-Instruct bootstraps instruction-following capability using a model's own generations.", "keywords: Self Instruct, synthetic instructions, bootstrap alignment, instruction tuning"),
        ("InstructGPT: Training Language Models to Follow Instructions", "InstructGPT fine-tunes models on human-written prompts using SFT and RLHF.", "keywords: InstructGPT, instruction following, human feedback, alignment, GPT-3"),
        ("Active Learning for Resource-Constrained Named Entity Recognition", "We present query-by-committee active learning strategies to minimize labeling overhead.", "keywords: active learning, NER, query by committee, label efficiency, token classification"),
        ("YOLOv8: Real-Time Object Detection and Instance Segmentation", "YOLOv8 introduces an anchor-free object detector with state-of-the-art accuracy.", "keywords: YOLOv8, object detection, real time inference, anchor free, instance segmentation"),
        ("Masked Autoencoders Are Scalable Vision Learners", "MAE shows that masking random patches of input images creates strong representations.", "keywords: MAE, masked autoencoders, vision transformer, self supervised, patch reconstruction"),
        ("RLAIF: Reinforcement Learning from AI Feedback", "RLAIF achieves alignment performance comparable to RLHF using LLM annotators.", "keywords: RLAIF, AI feedback, preference labeling, RLHF, alignment"),
        ("Toolformer: Language Models Can Teach Themselves to Use Tools", "Toolformer trains models to call external APIs (calculators, search engines) via API tokens.", "keywords: Toolformer, tool use, API call, self supervised planning, augmented language model"),
        ("Tree of Thoughts: Deliberate Problem Solving with Language Models", "Tree of Thoughts generalizes chain of thought prompting by searching trees of text segments.", "keywords: Tree of Thoughts, ToT, tree search, search algorithms, problem solving"),
        ("Self-Consistency in Chain-of-Thought Reasoning", "Self-consistency samples multiple reasoning paths and selects the majority vote.", "keywords: self consistency, majority vote, chain of thought, reasoning accuracy, LLM decoding"),
        ("Mamba: Linear-Time Sequence Modeling with Selective State Spaces", "Mamba proposes selective state space models that scale linearly with sequence length.", "keywords: Mamba, state space model, SSM, linear complexity, long context"),
        ("Byte-Pair Encoding (BPE) Tokenization Analysis", "We analyze the impact of vocabulary size on BPE tokenization and training compression.", "keywords: tokenization, BPE, vocabulary, compression ratio, byte pair encoding"),
        ("Quantization-Aware Training (QAT) for Edge Deployment", "QAT models weight rounding errors during training to maintain high-accuracy at 8-bits.", "keywords: QAT, quantization aware training, integer arithmetic, edge hardware, model optimization"),
        ("Retrieval-Augmented Reranking with Cross-Encoders", "This paper examines cross-encoder reranking over dual-encoder retrieved candidates.", "keywords: cross encoder, reranking, dual encoder, retrieval pipeline, MS MARCO")
    ]
    
    topic = topics[i - 21]
    AI_ML_PAPERS.append({
        "id": i,
        "title": f"A Study on {topic[0]}",
        "abstract": f"Abstract: {topic[1]} This paper presents a detailed study of the underlying mathematics, design structures, and experimental benchmarks.",
        "methodology": f"Methodology: We implement the framework using standard PyTorch models. We optimize using AdamW optimizer with cosine learning rate schedule. We deploy training over 8 NVIDIA H100 GPUs and analyze structural parameters.",
        "results": f"Results: The model shows strong competitive results against standard baselines. In terms of parameter efficiency, it achieves a 15% reduction in training epochs while maintaining test-set integrity.",
        "keywords": [w.strip() for w in topic[2].replace("keywords: ", "").split(",")]
    })

def generate_synthetic_docs(docs_dir, count=50):
    """
    Generates academic-style research papers in the target directory.
    Creates text files containing Title, Abstract, Introduction, Methodology, Results, and References.
    """
    os.makedirs(docs_dir, exist_ok=True)
    
    for idx, paper in enumerate(AI_ML_PAPERS[:count]):
        filename = f"paper_{idx+1:02d}_{paper['title'].lower().replace(' ', '_').replace(':', '').replace('(', '').replace(')', '').replace(',', '')}.txt"
        filepath = os.path.join(docs_dir, filename)
        
        keywords_str = ", ".join(paper["keywords"])
        
        content = f"""TITLE: {paper['title']}
AUTHORS: AI Research Consortium (Synthetic Generator)
AFFILIATION: Institute of Artificial Intelligence and Machine Learning Research

=========================================
ABSTRACT
=========================================
{paper['abstract']}

=========================================
1. INTRODUCTION
=========================================
Artificial Intelligence and Machine Learning have witnessed exponential growth in recent years. Specifically, progress in '{paper['title']}' has unlocked new capabilities across language and vision benchmarks.
In this study, we address the limitations of prior techniques and present an end-to-end evaluation. The main challenges in this domain involve computational overhead, optimization stability, and alignment to operational contexts. We investigate these through structured experiments.

=========================================
2. METHODOLOGY AND ALGORITHM
=========================================
To implement the core concepts of '{paper['title']}', we design a novel pipeline as follows:
{paper['methodology']}

Specifically, the model computes objective losses and gradients. The optimization space is constrained to key dimensions to prevent overfitting.
Let the objective function be defined as:
    Loss = Minimize_w [ sum_{{i=1}}^{{N}} L(f(x_i; w), y_i) ] + lambda * ||w||_2^2
where w represents weight parameters, x_i denotes data points, and lambda is the regularization weight.

=========================================
3. EXPERIMENTAL SETUP AND RESULTS
=========================================
We validate the proposed approach across standard benchmarks. The experimental results are summarized below:
{paper['results']}

-----------------------------------------
Performance Metrics Table:
-----------------------------------------
Metric              | Baseline Value | Ours (Proposed)
-----------------------------------------
Task Accuracy       | 76.4%          | 89.2%
Training Time (hrs) | 48.0           | 32.5
Inference Latency   | 120ms          | 45ms
F1-Score            | 0.745          | 0.887
-----------------------------------------

The data indicates that our formulation achieves higher generalization scores while reducing runtime overhead. This represents a significant improvement for real-world deployment.

=========================================
4. CONCLUSION AND FUTURE WORK
=========================================
We presented an analysis of '{paper['title']}'. Our results confirm that parameter constraints and structured optimization yield superior performance compared to traditional baselines. Future work will focus on scaling these systems to multi-modal regimes and reducing quantization loss during edge deployment.

=========================================
REFERENCES
=========================================
[1] Vaswani, A., et al. (2017). "Attention Is All You Need." Advances in Neural Information Processing Systems.
[2] Devlin, J., et al. (2018). "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding." arXiv preprint.
[3] Hu, E. J., et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models." arXiv preprint.
[4] Silver, D., et al. (2016). "Mastering the game of Go with deep neural networks and tree search." Nature.
[5] Keywords and Metadata Index: {keywords_str}
"""
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
            
    return len(os.listdir(docs_dir))

if __name__ == "__main__":
    # Test generation
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        count = generate_synthetic_docs(tmpdir, 50)
        print(f"Generated {count} papers in {tmpdir}")
