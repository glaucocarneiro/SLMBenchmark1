#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import json
import argparse
import asyncio
from asyncio import to_thread

import numpy as np
import pandas as pd
import requests


# =========================================================
# 🔧 Garantir que evaluation/ seja importável
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from evaluation.metrics import compute_overall_metrics, compute_macro_scores
from evaluation.utils import create_df_reasoning


# =========================================================
# CONFIGURAÇÕES GERAIS
# =========================================================
COLS = ["Must_have", "Nice_to_have"]
COLS_TO_SAVE = ["Question", "result", "recall", "precision", "contra"]
TASKS = ["is_entails", "is_contradict"]


# =========================================================
# CLIENTE HTTP (llama.cpp OpenAI-compatible)
# =========================================================
class LlamaCppOpenAIClient:
    """
    Cliente mínimo para llama.cpp server em modo OpenAI-compatible.
    Chama explicitamente /v1/chat/completions.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        timeout: int = 600,
        max_retries: int = 3,
        max_tokens: int = 16,
    ):
        self.base_url = self._normalize_base_url(base_url)
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = max_tokens

        self.chat_url = f"{self.base_url}/chat/completions"
        self.session = requests.Session()

    @staticmethod
    def _normalize_base_url(url: str) -> str:
        """
        Aceita:
          http://localhost:8080
          http://localhost:8080/
          http://localhost:8080/v1
          http://localhost:8080/v1/
        Normaliza para:
          http://localhost:8080/v1
        """
        url = url.strip().rstrip("/")
        if not url.endswith("/v1"):
            url = url + "/v1"
        return url

    def chat(self, prompt_text: str, system_text: str = "You are a strict NLI checker. Reply ONLY True or False.") -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,  # NLI deve ser curto
            "stream": False,
            "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": prompt_text},
            ],
        }

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self.session.post(self.chat_url, json=payload, timeout=self.timeout)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
                data = r.json()
                return data["choices"][0]["message"]["content"]
            except Exception as e:
                last_err = e
                # backoff leve
                time.sleep(min(2 * attempt, 8))

        raise RuntimeError(f"Falha ao chamar llama.cpp em {self.chat_url}. Último erro: {last_err}")


# =========================================================
# CLIENTE HTTP (Google Gemini API)
# =========================================================
class GeminiAPIClient:
    """Cliente mínimo para a Gemini API (Google AI Studio / generativelanguage).

    Implementa a mesma interface do cliente local (método .chat), para que o
    restante do pipeline de avaliação (NLI/judge) não precise mudar.

    Docs (generateContent):
      https://generativelanguage.googleapis.com/v1beta/{model=models/*}:generateContent
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        temperature: float = 0.0,
        timeout: int = 600,
        max_retries: int = 3,
        max_tokens: int = 16,
    ):
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY ausente. Defina a variável de ambiente GEMINI_API_KEY "
                "ou passe --gemini_api_key."
            )

        self.api_key = api_key
        self.model = model
        self.temperature = float(temperature)
        self.timeout = int(timeout)
        self.max_retries = int(max_retries)
        self.max_tokens = int(max_tokens)

        # Endpoint REST oficial (Gemini API)
        self.chat_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        self.session = requests.Session()

    def chat(self, prompt_text: str, system_text: str = "You are a strict NLI checker. Reply ONLY True or False.") -> str:
        # O campo oficial é `systemInstruction` (Content). Mantemos também uma
        # compatibilidade extra com `system_instruction` (snake_case) pois alguns
        # exemplos antigos usam essa forma.
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt_text}],
                }
            ],
            "systemInstruction": {
                "role": "system",
                "parts": [{"text": system_text}],
            },
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }

        headers = {
            "Content-Type": "application/json",
            # Recomendado para evitar expor a chave na URL
            "x-goog-api-key": self.api_key,
        }

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self.session.post(self.chat_url, json=payload, headers=headers, timeout=self.timeout)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")

                data = r.json()

                # Estrutura típica: candidates[0].content.parts[].text
                candidates = data.get("candidates") or []
                if not candidates:
                    # Se o prompt foi bloqueado, pode vir feedback sem candidates.
                    pf = data.get("promptFeedback")
                    raise RuntimeError(f"Resposta sem candidates. promptFeedback={pf}")

                parts = ((candidates[0].get("content") or {}).get("parts") or [])
                text = "".join([p.get("text", "") for p in parts]).strip()
                return text

            except Exception as e:
                last_err = e
                time.sleep(min(2 * attempt, 8))

        raise RuntimeError(f"Falha ao chamar Gemini API em {self.chat_url}. Último erro: {last_err}")


# =========================================================
# UTILIDADES
# =========================================================
def resolve_dataset_path(filename: str) -> str:
    candidates = [
        filename,
        os.path.join("dataset", filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Arquivo '{filename}' não encontrado. Tentativas: {candidates}")


def load_prompt(task: str) -> str:
    prompt_path = os.path.join("evaluation", "prompts", f"{task}.txt")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


def fill_prompt(template: str, llm_answer: str, answer: str, question: str) -> str:
    """
    Substitui placeholders típicos.
    Ajuste aqui se seus prompts usam outras chaves.
    """
    text = template
    text = text.replace("{llm_answer}", str(llm_answer))
    text = text.replace("{answer}", str(answer))
    text = text.replace("{question}", str(question))
    return text

# =========================================================
# GERACAO DO ARQUIVO DE RESULTADOS (quando --result_file nao existe)
# =========================================================
async def generate_results_file(
    result_file: str,
    dataset_file: str,
    generation_client: LlamaCppOpenAIClient,
    max_concurrency: int,
):
    """Gera o arquivo --result_file a partir do dataset (.jsonl).

    O arquivo gerado segue o formato esperado pelo pipeline de avaliacao:
    uma lista JSON (orient='records') contendo, no minimo:
      - Question
      - result  (resposta do modelo avaliado)

    Observacao: a avaliacao (NLI) sera feita depois por OUTRO modelo (judge).
    """
    os.makedirs(os.path.dirname(result_file) or '.', exist_ok=True)

    df_gt = pd.read_json(dataset_file, orient="records", lines=True)
    if "Question" not in df_gt.columns:
        raise ValueError("O dataset precisa ter a coluna 'Question'.")

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _gen_one(q: str) -> str:
        # Prompt simples e robusto para gerar respostas a partir da pergunta.
        # Se voce quiser incluir contexto/formatacao especifica, ajuste aqui.
        system_text = "You are a helpful assistant. Answer the user's question clearly and directly."
        async with semaphore:
            return await to_thread(generation_client.chat, q, system_text)

    tasks = [asyncio.create_task(_gen_one(str(q))) for q in df_gt["Question"].tolist()]
    answers = await asyncio.gather(*tasks, return_exceptions=True)

    records = []
    for q, a in zip(df_gt["Question"].tolist(), answers):
        if isinstance(a, Exception):
            print(f"⚠ Erro ao gerar resposta para pergunta: {str(q)[:80]}... -> {a}")
            a = ""
        records.append({"Question": q, "result": str(a)})

    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Arquivo de resultados gerado: {result_file}")
    print(f"✅ Total de respostas geradas: {len(records)}")



# =========================================================
# EXPERIMENTO PRINCIPAL
# =========================================================
async def run_experiment(results_file: str, version_name: str, dataset_file: str, client: LlamaCppOpenAIClient, max_concurrency: int):
    global ans_results

    # Semáforo global por experimento (limita concorrência real no server)
    semaphore = asyncio.Semaphore(max_concurrency)

    ans_results_dict = {}
    list_of_metric_dfs = []

    df_gt = pd.read_json(dataset_file, orient="records", lines=True)
    results = pd.read_json(results_file, orient="records")

    results = df_gt.loc[:, ["Question", "Must_have", "Nice_to_have"]].merge(
        results, on="Question", how="inner"
    )

    print(f"✔ Avaliando {len(results)} questões (de {len(df_gt)})")
    print("--------------------------------------------------")
    print(f"⚙️ Concurrency: {max_concurrency} | Timeout: {client.timeout}s | max_tokens: {client.max_tokens}")

    for col_name in COLS:
        for task in TASKS:
            print(f"→ Task: {task} | Coluna: {col_name}")

            # Aqui pode continuar usando gather, pois o semáforo limita o volume real
            await asyncio.gather(
                *[
                    run_single_nli_answer(idx, row, ans_results_dict, col_name, task, client, semaphore)
                    for idx, row in results.iterrows()
                ],
                return_exceptions=True,
            )

            metric_res = pd.DataFrame(ans_results_dict).T
            list_of_metric_dfs.append(metric_res)

        ans_results = pd.concat(list_of_metric_dfs, axis=1)

    results = pd.merge(results, ans_results, left_index=True, right_index=True)

    results = compute_overall_metrics(results, cols=COLS)
    macro_results = compute_macro_scores(results)

    print("\n📊 Macro Results:")
    print(json.dumps(macro_results, indent=4, ensure_ascii=False))

    os.makedirs(version_name, exist_ok=True)

    with open(f"{version_name}/macro_results.json", "w", encoding="utf-8") as f:
        json.dump(macro_results, f, indent=4, ensure_ascii=False)

    # Mantém nome do arquivo solicitado
    results.loc[:, COLS_TO_SAVE].to_csv(f"{version_name}/dataset_statistics.csv", index=False)

    df_reasoning = create_df_reasoning(results, TASKS, COLS)
    df_reasoning.to_csv(f"{version_name}/reasoning.csv", index=False)

    print(f"\n✅ Resultados salvos em: {version_name}/")
    print(f"✅ Confirmado: chamadas de AVALIAÇÃO (judge) via {client.chat_url}")


async def run_single_nli_answer(idx, row, ans_results_dict, col_name, task, client: LlamaCppOpenAIClient, semaphore: asyncio.Semaphore):
    answers = row[col_name]
    labels = []

    # Regra especial (mantida)
    if (task == "is_entails") and (col_name == "Nice_to_have"):
        ans_results_dict[idx] = {
            f"raw_label_{col_name}_{task}": ["False"] * len(answers),
            f"label_{col_name}_{task}": [False] * len(answers),
            f"avg_{col_name}_{task}": 0.0,
            f"sum_{col_name}_{task}": 0,
            f"n_{col_name}_{task}": 0,
        }
        return

    prompt_template = load_prompt(task)

    for answer in answers:
        try:
            prompt_text = fill_prompt(
                prompt_template,
                llm_answer=row["result"],
                answer=answer,
                question=row["Question"],
            )

            # ✅ LIMITA concorrência para não entupir o llama.cpp e estourar timeout
            async with semaphore:
                resp_text = await to_thread(client.chat, prompt_text)

            labels.append((resp_text, answer))
        except Exception as e:
            print(f"⚠ Erro NLI idx={idx}: {e}")
            labels.append(("False", answer))

    # Heurística do seu pipeline: procura "true" no retorno
    ans_true = ["true" in str(label[0]).lower()[-80:] for label in labels]

    ans_results_dict[idx] = {
        f"raw_label_{col_name}_{task}": labels,
        f"label_{col_name}_{task}": ans_true,
        f"avg_{col_name}_{task}": float(np.mean(ans_true)) if ans_true else 0.0,
        f"sum_{col_name}_{task}": int(np.sum(ans_true)) if ans_true else 0,
        f"n_{col_name}_{task}": len(labels),
    }


# =========================================================
# ARGUMENTOS
# =========================================================
def parse_arguments():
    parser = argparse.ArgumentParser(description="Avaliação local via llama.cpp (OpenAI-compatible)")

    parser.add_argument("--result_file", type=str, required=True)
    parser.add_argument("--version", type=str, required=True)
    parser.add_argument("--dataset_file", type=str, default="questions_w_answers.jsonl")

    parser.add_argument("--llama_base_url", type=str, default="http://localhost:8080")
    parser.add_argument("--llama_model", type=str, default="mistral")

    # === Modelo AVALIADOR (Judge / NLI) ===
    # Agora o avaliador usa a Gemini API (online).
    # Você pode passar a chave por --gemini_api_key ou via env GEMINI_API_KEY.
    parser.add_argument(
        "--gemini_api_key",
        type=str,
        default=os.getenv("GEMINI_API_KEY", ""),
        help="API key da Gemini API (Google AI Studio). Também aceita env GEMINI_API_KEY.",
    )

    parser.add_argument(
        "--gemini_model",
        type=str,
        default="gemini-2.0-flash",
        help="Modelo Gemini usado exclusivamente para avaliacao (judge/NLI).",
    )

    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--max_tokens", type=int, default=16)

    # ✅ O MAIS IMPORTANTE para resolver seu problema de timeout:
    # 12 CPU + 16GB VRAM: comece com 4; se ficar estável, tente 6.
    parser.add_argument("--max_concurrency", type=int, default=4)

    return parser.parse_args()


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    args = parse_arguments()

    dataset_path = resolve_dataset_path(args.dataset_file)

    # =========================================================
    # Dois clientes:
    # - generation_client (porta 8080): modelo avaliado (NAO muda)
    # - evaluation_client (Gemini API): modelo avaliador (judge/NLI) (SUBSTITUIDO)
    # =========================================================
    generation_client = LlamaCppOpenAIClient(
        base_url=args.llama_base_url,
        model=args.llama_model,
        temperature=args.temperature,
        timeout=args.timeout,
        max_retries=args.max_retries,
        max_tokens=args.max_tokens,
    )

    evaluation_client = GeminiAPIClient(
        api_key=args.gemini_api_key,
        model=args.gemini_model,
        temperature=0.0,  # juiz deterministico
        timeout=args.timeout,
        max_retries=args.max_retries,
        max_tokens=16,
    )

    # Testes rapidos: confirma que geracao (local) e avaliacao (Gemini) estao OK
    try:
        test_gen = generation_client.chat("Reply only with: OK", system_text="Reply ONLY OK.")
        print(f"✅ Teste modelo AVALIADO (geracao) em {generation_client.chat_url}: {test_gen.strip()[:50]}")
    except Exception as e:
        print(f"⚠ Falha ao testar modelo AVALIADO (porta 8080): {e}")

    try:
        test_eval = evaluation_client.chat("Reply only with: OK", system_text="Reply ONLY OK.")
        print(f"✅ Teste modelo AVALIADOR (Gemini) em {evaluation_client.chat_url}: {test_eval.strip()[:50]}")
    except Exception as e:
        print(f"⚠ Falha ao testar modelo AVALIADOR (Gemini API): {e}")
        raise

    # IMPORTANTE: A avaliacao (NLI) deve ser feita SOMENTE pelo modelo avaliador (Gemini API)

    # Se o arquivo de resultados nao existir, ele deve ser GERADO usando o modelo avaliado (porta 8080)
    if not os.path.exists(args.result_file):
        print(f"ℹ '--result_file' nao encontrado: {args.result_file}")
        print("ℹ Gerando respostas com o modelo AVALIADO (porta 8080) a partir do dataset...")
        asyncio.run(
            generate_results_file(
                result_file=args.result_file,
                dataset_file=dataset_path,
                generation_client=generation_client,
                max_concurrency=args.max_concurrency,
            )
        )

    asyncio.run(
        run_experiment(
            results_file=args.result_file,
            version_name=args.version,
            dataset_file=dataset_path,
            client=evaluation_client,
            max_concurrency=args.max_concurrency,
        )
    )
