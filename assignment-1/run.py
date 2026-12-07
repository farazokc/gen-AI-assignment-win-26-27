import getpass
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

from groq import APIConnectionError, APIStatusError, Groq


ROOT = Path(__file__).resolve().parent
MODEL = "openai/gpt-oss-20b"
CATEGORIES = {
    "contradictory_results": "Opposing results for the same scientific question.",
    "methodological_disagreement": "Different methods, data, or setups lead to different conclusions.",
    "replication_failure": "A later study fails to reproduce an earlier finding.",
    "definition_scope_mismatch": "The studies differ in definitions, populations, or conditions.",
    "effect_size_disagreement": "The effects point in the same direction but differ substantially in size.",
    "outdated_information": "Newer evidence challenges an earlier claim.",
}
FIELDS = {
    "conflicting_claim": {"type": "string"},
    "conflict_type": {"type": "string", "enum": list(CATEGORIES)},
    "explanation": {"type": "string"},
}
INSTRUCTIONS = (
    "Identify the main scientific disagreement using only the two abstracts. "
    "Return a JSON object with conflicting_claim, conflict_type, and explanation. "
    "Write the explanation in two to four sentences. Allowed conflict types: "
    + ", ".join(CATEGORIES)
    + "."
)
STRATEGIES = {
    "direct": "Identify the claim and select the best-fitting category.",
    "structured": (
        "Before answering, compare the studies' research question, populations, designs, "
        "outcome measures, and findings. Decide whether the findings conflict under comparable "
        "conditions or whether differences in scope or methods explain the disagreement. "
        "Use the comparison to explain the conflict. Category definitions:\n"
        + "\n".join(f"- {name}: {definition}" for name, definition in CATEGORIES.items())
    ),
    "evidence-first": (
        "Identify what each study actually measured and found before choosing a category. "
        "First check whether the later study explicitly tries to reproduce an earlier "
        "finding. If it does and the finding does not recur, choose replication_failure. "
        "Otherwise compare the outcome measures, populations, conditions, and designs. "
        "Choose definition_scope_mismatch when the studies address meaningfully different "
        "outcomes, populations, or conditions. Choose methodological_disagreement when the "
        "key difference is how the studies test or measure the shared claim. Reserve "
        "contradictory_results for opposing findings on a comparable outcome under "
        "comparable conditions. A nonsignificant effect does not establish an opposite "
        "effect. Consider effect_size_disagreement for substantially different effects "
        "in the same direction, and outdated_information when newer evidence supersedes "
        "an earlier claim. Ground the explanation in one specific finding from each "
        "abstract and state why the chosen category fits."
    ),
    "decision-rules": (
        "Before classifying, state internally for each study what was compared, in which "
        "setting, and what the reported number or outcome actually measures. Then apply "
        "the first rule below that explains the main disagreement.\n"
        "1. Replication failure: The later paper explicitly retries the earlier test "
        "and fails to reproduce the focal result. A null result does not establish a "
        "reversal. Example: a repeat of a visual-search experiment finds no benefit from "
        "a cue that improved response time in the original experiment.\n"
        "2. Definition or scope mismatch: The results apply to different practical "
        "settings or use different definitions of the headline quantity. Treat totals "
        "and rates with different denominators as different quantities, even if both "
        "are called performance or efficiency. Example: one irrigation study increases "
        "weekly yield per orchard, while another reports lower yield per liter in "
        "greenhouses. Both can be true in their own settings.\n"
        "3. Methodological disagreement: The studies ask the same broad question and "
        "target a similar intervention, but their comparison groups, outcome instruments, "
        "or measurement timing support different conclusions. Example: a controlled "
        "study of a short music program finds improved sleep on a standardized scale. "
        "A before-and-after study of the program finds mixed results in daily sleep "
        "diaries. The studies tested the benefit differently.\n"
        "4. Use contradictory_results only when the focal outcome and reference "
        "comparison are comparable and the findings point in opposite directions. "
        "A benefit in one study and mixed or nonsignificant results in another do "
        "not by themselves meet that test. Use effect_size_disagreement when comparable "
        "effects point the same way but differ greatly in size. Use outdated_information "
        "when the main issue is that later evidence supersedes an earlier claim.\n"
        "Ground the final explanation in both actual abstracts. In the JSON, use the "
        "exact category identifier from the allowed list."
    ),
    "classification-check": (
        "Classify the relationship between the two studies, rather than the direction "
        "of their headlines. Apply these checks in order.\n"
        "A. If the second abstract explicitly calls the study a direct replication "
        "and reports that the original advantage was absent, select replication_failure.\n"
        "B. Select definition_scope_mismatch when the participants perform "
        "fundamentally different tasks and the headline outcome is measured on "
        "a different basis in each setting, such as total output versus output "
        "per hour. Give this rule priority over rule C even if the study designs "
        "also differ. A planned intervention for volunteers and an emergency "
        "shift affecting a different workforce may share a name while testing "
        "different working conditions. Different instruments for a shared "
        "construct alone do not qualify for rule B.\n"
        "C. If rule B does not apply, select methodological_disagreement when both studies test a similar "
        "intervention over a similar time window and the key discrepancy is how "
        "they assess its benefit. Examples include a comparison with a randomized "
        "control group versus within-person tracking, or a broad rating scale "
        "versus separate measures of related dimensions. Use this rule for such "
        "measurement differences even when samples differ. A mix of beneficial "
        "and adverse changes does not establish an opposite overall effect.\n"
        "D. Only select contradictory_results when the abstracts provide evidence "
        "of opposite effects for the same measure and comparison in comparable "
        "settings. Check effect_size_disagreement for substantially different "
        "magnitudes in the same direction or outdated_information for a claim "
        "superseded by newer evidence.\n"
        "In the explanation, name the decisive evidence for the rule you applied. "
        "Check that conflict_type agrees with that evidence."
    ),
}


def ask_groq(client, strategy, abstracts):
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": f"{strategy}\n\n{abstracts}"},
        ],
        temperature=0,
        reasoning_effort="low",
        max_completion_tokens=2048,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "scientific_conflict",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": FIELDS,
                    "required": list(FIELDS),
                    "additionalProperties": False,
                },
            },
        },
    )
    choice = completion.choices[0]
    if choice.finish_reason != "stop" or not choice.message.content:
        raise ValueError(f"Empty or incomplete response ({choice.finish_reason}).")
    result = json.loads(choice.message.content)
    if (
        not isinstance(result, dict)
        or result.keys() != FIELDS.keys()
        or any(not isinstance(value, str) or not value.strip() for value in result.values())
        or result["conflict_type"] not in CATEGORIES
    ):
        raise ValueError("The response did not match the conflict schema.")
    return result


def describe_http_error(error, api_key):
    status = f"HTTP {error.status_code} ({MODEL})"
    body = error.body
    details = body.get("error", body) if isinstance(body, dict) else None
    message = details.get("message") if isinstance(details, dict) else None
    if isinstance(message, str) and message.strip():
        safe_message = " ".join(message.replace(api_key, "[redacted]").split())
        return f"{status}: {safe_message}"
    if isinstance(body, str):
        edge_error = re.search(r"error code:\s*(\d{4})\b", body, re.IGNORECASE)
        if edge_error:
            return f"{status}. Gateway error code {edge_error[1]}."
    return f"{status}. No Groq JSON error details were returned."


def main():
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key and sys.stdin.isatty():
        api_key = getpass.getpass("Groq API key: ").strip()
    if not api_key:
        raise SystemExit("Set GROQ_API_KEY or run from an interactive terminal.")

    pairs = json.loads((ROOT / "abstracts.json").read_text(encoding="utf-8"))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    output_dir = Path(mkdtemp(prefix=f"{timestamp}-", dir=outputs))

    with Groq(api_key=api_key, timeout=60, max_retries=1) as client:
        for pair_id, pair in pairs.items():
            abstracts = (
                f"Paper A ({pair['paper_a']['citation']})\n{pair['paper_a']['abstract']}\n\n"
                f"Paper B ({pair['paper_b']['citation']})\n{pair['paper_b']['abstract']}"
            )
            for name, strategy in STRATEGIES.items():
                path = output_dir / f"{pair_id}-{name}.json"
                try:
                    result = ask_groq(client, strategy, abstracts)
                except APIStatusError as error:
                    message = describe_http_error(error, api_key)
                    raise SystemExit(f"{pair_id} / {name}: {message}") from None
                except APIConnectionError as error:
                    raise SystemExit(f"{pair_id} / {name}: Could not reach the Groq API.") from None
                except (ValueError, IndexError) as error:
                    raise SystemExit(f"{pair_id} / {name}: {error}") from None
                path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
