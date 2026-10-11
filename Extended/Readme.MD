# SLMBenchmark2

We evaluated a total of 16 language models variants obtained from the [Hugging Face](https://huggingface.co/) platform. These variantes include four models familys, two general-purpose models familly and two domain-specific models for the medical field.

# Models Selected 

| Model              | Category          | Link |
|--------------------|------------------|------|
| Mistral-7B         | General-Purpose  | [View Model](https://huggingface.co/MaziyarPanahi/Mistral-7B-Instruct-v0.3-GGUF) |
| Qwen3-4B           | General-Purpose  | [View Model](https://huggingface.co/byteshape/Qwen3-4B-Instruct-2507-GGUF) |
| Llama-3-8B         | General-Purpose  | [View Model](https://huggingface.co/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF) |
| Meditron-7B        | Medical          | [View Model](https://huggingface.co/TheBloke/meditron-7B-GGUF) |
| BioMistral-7B      | Medical          | [View Model](https://huggingface.co/BioMistral/BioMistral-7B-GGUF) |
| Meerkat-7B         | Medical          | [View Model](https://huggingface.co/RichardErkhov/dmis-lab_-_meerkat-7b-v1.0-gguf) |
| Meerkat-8B         | Medical          | [View Model](https://huggingface.co/bartowski/llama-3-meerkat-8b-v1.0-GGUF) |
| OctoMed-7B         | Medical          | [View Model](https://huggingface.co/mradermacher/OctoMed-7B-GGUF) |
| HuatuoGPT-o1-7B    | Medical          | [View Model](https://huggingface.co/QuantFactory/HuatuoGPT-o1-7B-GGUF) |
| Med-Alpaca-2-7b    | Medical          | [View Model](https://huggingface.co/mradermacher/Med-Alpaca-2-7b-chat-GGUF) |
| MedGemma-1.5-4b    | Medical          | [View Model](https://huggingface.co/unsloth/medgemma-1.5-4b-it-GGUF) |

# Dataset

We used the dataset provided by the K-QA Benchmark project, which contains 201 question–answer pairs. The dataset is publicly available at:  
[K-QA Benchmark Dataset](https://github.com/Itaymanes/K-QA/blob/main/dataset/questions_w_answers.jsonl)

# Evaluation

We used a Python-based evaluation script ("avaliacao_local_20260120_1336_per.py") to assess the performance of the selected models. The script is publicly available at:  
[Evaluation Script](https://github.com/glaucocarneiro/SLMBenchmark1/blob/main/avaliacao_local_20260120_1336_per.py)

The additional evaluation packages (metrics and utilities) are available in the K-QA repository at:  
[K-QA Evaluation Repository](https://github.com/Itaymanes/K-QA/tree/main/evaluation)

The evaluation was conducted using the following metrics:

- **Hallucination Rate Metric**: measures the frequency at which the model generates incorrect or non-factual information not supported by the reference data.
- **Comprehensiveness Metric**: evaluates how completely the model’s response covers the expected information in the reference answer.

# Local Assessment Environment

For the inference pipeline, we employed the llama.cpp server tool (version 6992), utilizing the llama-server backend to load and execute the models in the GGUF (GPT-Generated Unified Format) ecosystem.

- **Step 1**: Load the Response Generator Model by executing the command:

  ~/llama.cpp/build/bin/llama-server \
  -m /home/marcelo-west/Modelos/Validar/Mistral-7B-Instruct-v0.3.Q8_0.gguf \
  -c 8192 \
  --port 8080 \
  -ngl 999

- **Step 2**: Execute the Model Evaluation Script by running the command:

  python3 avaliacao_local_20260120_1336_per.py \
  --result_file resultados_mistral.json \
  --version exp_local_mistral_GPU_GEMINI \
  --dataset_file dataset/questions_w_answers.jsonl \
  --llama_base_url http://localhost:8080 \
  --llama_model mistral-7b_GPU_GEMINI \
  --temperature 0.0 \
  --timeout 600 \
  --max_tokens 256 \
  --max_concurrency 4 \
  --gemini_api_key AIzaSyDs8RNh4qmQj5YH9AnwaiBKjYS8ny_g4-U
  
- **Observations**: For each of the models selected on the Hugging Face Platform, perform steps 1 and 2, changing the GGUF file name of the model in each round.

# Results

The evaluation results are publicly available at:  [SLMBenchmark1](https://github.com/glaucocarneiro/SLMBenchmark1/tree/main/Results). 

Access the folder of results for each of the models and look for the file "macro_results.json" that contains the metric results.



