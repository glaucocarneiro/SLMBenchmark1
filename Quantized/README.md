# SLMBenchmark3

We evaluated a total of 16 language models variants obtained from the [Hugging Face](https://huggingface.co/) platform. These variantes include four models familys, two general-purpose models familly and two domain-specific familly for the medical field.

# Models Selected 

| ID | Family | Variant | Category | Link |
|:---:|---|---|---|---|
| 1 | **InternistAI-7B-v0.2** | `base-7b-v0.2.Q4_K_M.gguf` | Medical | [View Model](https://huggingface.co/QuantFactory/internistai-base-7b-v0.2-GGUF) |
| 2 | | `base-7b-v0.2.Q5_K_M.gguf` | Medical | [View Model](https://huggingface.co/QuantFactory/internistai-base-7b-v0.2-GGUF) |
| 3 | | `base-7b-v0.2.Q6_K.gguf` | Medical | [View Model](https://huggingface.co/QuantFactory/internistai-base-7b-v0.2-GGUF) |
| 4 | | `base-7b-v0.2.Q8_0.gguf` | Medical | [View Model](https://huggingface.co/QuantFactory/internistai-base-7b-v0.2-GGUF) |
| 5 | **Falcon-7B-Instruct** | `falcon-7b-instruct.Q4_K_M.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/falcon-7b-instruct-GGUF) |
| 6 | | `falcon-7b-instruct.Q5_K_M.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/falcon-7b-instruct-GGUF) |
| 7 | | `falcon-7b-instruct.Q6_K.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/falcon-7b-instruct-GGUF) |
| 8 | | `falcon-7b-instruct.Q8_0.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/falcon-7b-instruct-GGUF) |
| 9 | **Granite-3.0-8B-Instruct** | `granite-3.0-8b-instruct-Q4_K_M.gguf` | Medical | [View Model](https://huggingface.co/bartowski/granite-3.0-8b-instruct-GGUF) |
| 10 | | `granite-3.0-8b-instruct-Q5_K_M.gguf` | Medical | [View Model](https://huggingface.co/bartowski/granite-3.0-8b-instruct-GGUF) |
| 11 | | `granite-3.0-8b-instruct-Q6_K_L.gguf` | Medical | [View Model](https://huggingface.co/bartowski/granite-3.0-8b-instruct-GGUF) |
| 12 | | `granite-3.0-8b-instruct-Q8_0.gguf` | Medical | [View Model](https://huggingface.co/bartowski/granite-3.0-8b-instruct-GGUF) |
| 13 | **M1-7B-1K** | `m1-7B-1K.Q4_K_M.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/m1-7B-1K-GGUF) |
| 14 | | `m1-7B-1K.Q5_K_M.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/m1-7B-1K-GGUF) |
| 15 | | `m1-7B-1K.Q6_K.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/m1-7B-1K-GGUF) |
| 16 | | `m1-7B-1K.Q8_0.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/m1-7B-1K-GGUF) |
| 17 | **Yi-1.5-9B-Chat** | `Yi-1.5-9B-Chat-Q4_K_M.gguf` | Medical | [View Model](https://huggingface.co/second-state/Yi-1.5-9B-Chat-GGUF) |
| 18 | | `Yi-1.5-9B-Chat-Q5_K_M.gguf` | Medical | [View Model](https://huggingface.co/second-state/Yi-1.5-9B-Chat-GGUF) |
| 19 | | `Yi-1.5-9B-Chat-Q6_K.gguf` | Medical | [View Model](https://huggingface.co/second-state/Yi-1.5-9B-Chat-GGUF) |
| 20 | | `Yi-1.5-9B-Chat-Q8_0.gguf` | Medical | [View Model](https://huggingface.co/second-state/Yi-1.5-9B-Chat-GGUF) |
| 21 | **Llama-3.1-8B-UltraMedical** | `Llama-3.1-8B-UltraMedical.Q4_K_M.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/Llama-3.1-8B-UltraMedical-GGUF) |
| 22 | | `Llama-3.1-8B-UltraMedical.Q5_K_M.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/Llama-3.1-8B-UltraMedical-GGUF) |
| 23 | | `Llama-3.1-8B-UltraMedical.Q6_K.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/Llama-3.1-8B-UltraMedical-GGUF) |
| 24 | | `Llama-3.1-8B-UltraMedical.Q8_0.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/Llama-3.1-8B-UltraMedical-GGUF) |
| 25 | **MMedS-Llama-3-8B** | `MMedS-Llama-3-8B.Q4_K_M.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/MMedS-Llama-3-8B-GGUF) |
| 26 | | `MMedS-Llama-3-8B.Q5_K_M.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/MMedS-Llama-3-8B-GGUF) |
| 27 | | `MMedS-Llama-3-8B.Q6_K.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/MMedS-Llama-3-8B-GGUF) |
| 28 | | `MMedS-Llama-3-8B.Q8_0.gguf` | Medical | [View Model](https://huggingface.co/mradermacher/MMedS-Llama-3-8B-GGUF) |


# Dataset

We used the dataset provided by the K-QA Benchmark project, which contains 201 question–answer pairs. The dataset is publicly available at:  
[K-QA Benchmark Dataset](https://github.com/Itaymanes/K-QA/blob/main/dataset/questions_w_answers.jsonl)

# Evaluation

We used a Python-based evaluation script ("avaliacao_local_20260120_1336_per.py") to assess the performance of the selected variants. The script is publicly available at:  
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
  -m /home/marcelo-west/Modelos/Validar/Qwen3-4B-Instruct-2507-IQ2_S-2.34bpw.gguf \
  -c 8192 \
  --port 8080 \
  -ngl 999

- **Step 2**: Execute the Model Evaluation Script by running the command:

  python3 avaliacao_local_20260120_1336_per.py \
  --result_file resultados_Qwen3-4B-Instruct-2507-IQ2_S-2.json \
  --version exp_local_gpt-5.6-sol \
  --dataset_file dataset/questions_w_answers.jsonl \
  --llama_base_url http://localhost:8080 \
  --llama_model gpt-5.6-sol \
  --temperature 0.0 \
  --timeout 600 \
  --max_tokens 256 \
  --max_concurrency 4 \
  --gemini_api_key (your key)
  
- **Observations**: For each of the variants selected on the Hugging Face Platform, perform steps 1 and 2, changing the GGUF file name of the model in each round.

# Results

The evaluation results are publicly available at:  [SLMBenchmark3](https://github.com/glaucocarneiro/SLMBenchmark1/blob/main/Extended/Extended_Results). 

Access the folder of results for each of the models and look for the file "macro_results.json" that contains the metric results.




