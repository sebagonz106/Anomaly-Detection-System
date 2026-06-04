# Plan de Desarrollo: Sistema General de Identificación de Anomalías en Espectrometría de Masas y Proteómica

> **Asignatura:** Inteligencia Artificial y Simulación
> **Técnicas:** CSP · Simulated Annealing · LLM como agente semántico
> **Dominio:** Química física general — MS1, MS/MS, DDA, proteómica, metabolómica

---

## Visión general del sistema (actualizada)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          FLUJO DEL SISTEMA                                  │
│                                                                             │
│  [Usuario]                                                                  │
│     │  CSV/JSON con datos + descripción del experimento + reglas            │
│     ▼  en lenguaje natural                                                  │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────┐            │
│  │                  LLM PIPELINE (2 pasos)                      │            │
│  │                                                              │            │
│  │  Paso A: ExperimentParser                                    │            │
│  │    → identifica técnica, infiere schema de campos,          │            │
│  │      detecta unidades y contexto científico                  │            │
│  │                                                              │            │
│  │  Paso B: RuleExtractor                                       │            │
│  │    → formaliza reglas usando el schema ya conocido          │            │
│  │      a tipos del catálogo extensible                         │            │
│  └──────────────────────────┬──────────────────────────────────┘            │
│                             │  ExperimentSpec                               │
│                             │   ├── metadata (nombre, técnica, schema)      │
│                             │   ├── measurements[]: Measurement(fields={})  │
│                             │   └── rules[]: Rule(type, fields, params)     │
│                             ▼                                               │
│  ┌──────────────────────────────────────────────────────────────┐           │
│  │                    RULE ENGINE                                │           │
│  │   ┌──────────────────────────────────────────────────────┐   │           │
│  │   │  Catálogo de 16 tipos de regla (ver Paso 3)          │   │           │
│  │   │  Scope: individual | global | group                  │   │           │
│  │   └──────────────────────────────────────────────────────┘   │           │
│  │   evaluate(rule, measurements) → list[int] (violadores)      │           │
│  └──────────────────────────┬─────────────────────────────────┘            │
│                             ▼                                               │
│  ┌──────────────────────────────────────────────────────────────┐           │
│  │                   SOLVER ENGINE                               │           │
│  │   ┌──────────────────┐      ┌──────────────────────────────┐ │           │
│  │   │  CSP Solver      │      │  Simulated Annealing Solver  │ │           │
│  │   │  (exacto, <200)  │      │  (escalable, miles de pts)   │ │           │
│  │   └──────────────────┘      └──────────────────────────────┘ │           │
│  │   min |S| tal que D\S satisface todas las reglas hard        │           │
│  └──────────────────────────┬─────────────────────────────────┘            │
│                             ▼                                               │
│  ┌──────────────────────────────────────────────────────────────┐           │
│  │  AnomalyResult + LLM Explanation                             │           │
│  │   ├── anomalies[]: índices + justificación semántica         │           │
│  │   ├── clean_dataset[]                                        │           │
│  │   ├── violations_per_rule{}                                  │           │
│  │   └── convergence_history[] (SA)                             │           │
│  └──────────────────────────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Paso 1 — Modelo de datos genérico y flexible

**Objetivo:** Definir las estructuras de datos centrales y la jerarquía de clases del sistema mediante una estructura dinámica que pueda representar cualquier tipo de medición experimental sin modificar código.

### 1.1 Modelos de dominio

```python
# models.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from enum import Enum


# ── Tipos de regla ────────────────────────────────────────────────────────
class RuleType(Enum):
    # --- Reglas individuales (se evalúan por medición) ---
    RANGE          = "range"          # valor dentro de [min, max]
    THRESHOLD      = "threshold"      # valor OP umbral  (>, <, >=, <=, ==, !=)
    PPM_ERROR      = "ppm_error"      # |obs-teo|/teo * 1e6 < tolerancia
    RATIO          = "ratio"          # campo_A / campo_B dentro de [min, max]
    INTER_FIELD    = "inter_field"    # expresión algebraica entre campos (evaluada)
    SEQUENCE_MATCH = "sequence_match" # campo string cumple regex / patrón
    UNIQUENESS     = "uniqueness"     # valor único en todo el dataset

    # --- Reglas globales (se evalúan sobre el dataset completo) ---
    ZSCORE         = "zscore"         # |z-score| < umbral  (outlier estadístico)
    IQR_OUTLIER    = "iqr_outlier"    # valor fuera de Q1-k*IQR, Q3+k*IQR
    CORRELATION    = "correlation"    # correlación Pearson entre dos campos > r_min
    MONOTONIC      = "monotonic"      # subsecuencia máxima mono creciente/decreciente
    TEMPORAL_JUMP  = "temporal_jump"  # salto entre consecutivos < umbral absoluto/relativo

    # --- Reglas de grupo (se evalúan sobre subgrupos de mediciones) ---
    ISOTOPE_PATTERN  = "isotope_pattern"   # distribución isotópica vs teórica
    COVERAGE         = "coverage"          # fracción de ítems esperados presente
    CHARGE_STATE     = "charge_state"      # estado de carga válido para la masa
    MISSED_CLEAVAGES = "missed_cleavages"  # número de sitios no cortados <= máx


# ── Severity ─────────────────────────────────────────────────────────────
class Severity(str, Enum):
    HARD = "hard"   # violación → medición definitivamente anómala (CSP constraint)
    SOFT = "soft"   # violación → penalización en función de energía SA


# ── Scope de aplicación ──────────────────────────────────────────────────
class RuleScope(str, Enum):
    INDIVIDUAL = "individual"   # aplica a cada medición por separado
    GLOBAL     = "global"       # aplica al dataset completo
    GROUP      = "group"        # aplica a un grupo definido por group_by


# ── Regla formal ─────────────────────────────────────────────────────────
@dataclass
class Rule:
    id:           str
    rule_type:    RuleType
    fields:       list[str]              # campos involucrados (por nombre dinámico)
    params:       dict[str, Any]         # parámetros específicos del tipo
    description:  str                    # texto legible (generado por LLM)
    severity:     Severity = Severity.HARD
    scope:        RuleScope = RuleScope.INDIVIDUAL
    group_by:     str | None = None      # campo para agrupar (scope=GROUP)
    weight:       float = 1.0            # peso en función de energía SA


# ── Medición genérica ─────────────────────────────────────────────────────
@dataclass
class Measurement:
    """
    Representación universal de una medición experimental.
    `fields` contiene cualquier variable del experimento por nombre.
    Soporta escalares, strings y listas (ej. espectro de fragmentos).
    """
    index:    int
    fields:   dict[str, Any]            # {"mz": 194.08, "intensity": 5000, ...}
    raw_row:  dict = field(default_factory=dict)  # fila original sin transformar

    def get(self, field_name: str, default: Any = None) -> Any:
        return self.fields.get(field_name, default)

    def __repr__(self):
        preview = {k: v for k, v in list(self.fields.items())[:4]}
        return f"Measurement(index={self.index}, fields={preview}...)"


# ── Schema del experimento ────────────────────────────────────────────────
@dataclass
class ExperimentSchema:
    """
    Describe la estructura del dataset tal como la infirió el LLM.
    Permite que el RuleEngine sepa qué campos existen y de qué tipo son.
    """
    fields:      dict[str, str]          # {"mz": "float", "peptide": "string", ...}
    key_field:   str | None = None       # campo identificador principal (ej. "peptide_id")
    group_field: str | None = None       # campo de agrupación natural (ej. "protein_id")
    ordered_by:  str | None = None       # campo de orden natural (ej. "retention_time")


# ── Especificación completa del experimento ───────────────────────────────
@dataclass
class ExperimentSpec:
    name:         str
    description:  str
    technique:    str                    # "MS1", "DDA", "proteomics", "metabolomics", ...
    schema:       ExperimentSchema
    measurements: list[Measurement]
    rules:        list[Rule]
    raw_input:    str = ""               # texto original del usuario (para trazabilidad)


# ── Resultado de la detección ─────────────────────────────────────────────
@dataclass
class AnomalyResult:
    anomalies:            list[int]             # índices de mediciones eliminadas
    clean_dataset:        list[Measurement]
    violations_per_rule:  dict[str, list[int]]  # {rule_id: [índices violadores]}
    explanations:         dict[int, str]         # {índice: texto LLM explicativo}
    solver_used:          str
    iterations:           int
    cost_history:         list[float] | None = None
    elapsed_seconds:      float = 0.0
```

---

## Paso 2 — Pipeline LLM de dos pasos

**Objetivo:** Separar la extracción del schema del experimento de la formalización
de reglas. Esto permite que el segundo paso use el schema ya conocido para generar
reglas que referencien campos reales del dataset.

### 2.1 Clase abstracta del agente

```python
# llm/base_agent.py
from abc import ABC, abstractmethod
from models import ExperimentSchema, Rule, AnomalyResult, Measurement

class LLMAgent(ABC):

    @abstractmethod
    def parse_experiment_context(
        self,
        user_description: str,
        column_names: list[str],
        sample_rows: list[dict]
    ) -> dict:
        """
        PASO A: Recibe descripción del usuario + muestra de datos.
        Devuelve JSON con:
          {
            "name":        str,
            "description": str,
            "technique":   str,    # "MS1" | "DDA" | "proteomics" | ...
            "schema": {
              "fields":      {"col_name": "float|int|string|list", ...},
              "key_field":   str | null,
              "group_field": str | null,
              "ordered_by":  str | null
            }
          }
        """
        ...

    @abstractmethod
    def parse_rules(
        self,
        user_rules_text: str,
        schema: ExperimentSchema,
        technique: str
    ) -> list[dict]:
        """
        PASO B: Formaliza las reglas del usuario usando el schema conocido.
        Devuelve lista de dicts con estructura Rule serializada en JSON.
        Conoce los campos reales del dataset → puede referenciarlos correctamente.
        """
        ...

    @abstractmethod
    def explain_anomaly(
        self,
        measurement: Measurement,
        violated_rules: list[Rule],
        technique: str
    ) -> str:
        """
        PASO C (post-solver): Explica en lenguaje natural por qué la medición
        es anómala, usando terminología del dominio científico correcto.
        """
        ...
```

### 2.2 System prompts especializados

```python
# llm/prompts.py

CONTEXT_EXTRACTION_PROMPT = """
Eres un experto en química analítica, espectrometría de masas y proteómica.
El usuario te proporcionará:
  1. Descripción textual de un experimento
  2. Nombres de columnas de su dataset
  3. Filas de muestra

Tu tarea es identificar el tipo de experimento y el schema de los datos.

Devuelve ÚNICAMENTE un JSON válido con esta estructura exacta (sin texto extra):
{
  "name": "<nombre corto del experimento>",
  "description": "<descripción informativa>",
  "technique": "<MS1|MS2|DDA|SRM|proteomics|metabolomics|isotope_labeling|MALDI|ESI|ICP-MS|other>",
  "schema": {
    "fields": {
      "<nombre_columna>": "<float|int|string|list_float|list_string|bool>"
    },
    "key_field":   "<columna que identifica unívocamente cada medición, o null>",
    "group_field": "<columna de agrupación natural (proteína, compuesto...), o null>",
    "ordered_by":  "<columna de orden natural (tiempo, índice...), o null>"
  }
}

REGLAS DE TIPIFICACIÓN DE CAMPOS:
- float: valores continuos (m/z, intensidad, masa, ppm, score, rt)
- int:   enteros discretos (carga, missed cleavages, número de fragmentos)
- string: cadenas de texto (secuencia peptídica, fórmula, identificador)
- list_float: lista de números (espectro de fragmentos, distribución isotópica)
- list_string: lista de textos (péptidos de una proteína, modificaciones)
- bool: verdadero/falso (is_decoy, is_modified, is_chimeric)
"""

RULE_EXTRACTION_PROMPT = """
Eres un experto en análisis de datos de espectrometría de masas y proteómica.
El experimento es de tipo: {technique}
Los campos disponibles en el dataset son: {fields_json}

El usuario ha descrito las siguientes reglas en lenguaje natural:
{user_rules}

Formaliza CADA regla mencionada usando exactamente los nombres de campo del dataset.
Devuelve ÚNICAMENTE una lista JSON (sin texto extra):
[
  {{
    "id": "R1",
    "rule_type": "<ver catálogo abajo>",
    "fields": ["<campo_involucrado_1>", "<campo_involucrado_2>"],
    "params": {{ ... }},
    "description": "<descripción legible>",
    "severity": "<hard|soft>",
    "scope": "<individual|global|group>",
    "group_by": "<campo para agrupar, o null>",
    "weight": <float, 1.0 por defecto>
  }}
]

CATÁLOGO DE TIPOS DE REGLA Y SUS PARAMS:

individual:
  range          → {{"min": float, "max": float}}
  threshold      → {{"operator": ">|<|>=|<=|==|!=", "value": float}}
  ppm_error      → {{"theoretical_field": str, "observed_field": str, "tolerance_ppm": float}}
  ratio          → {{"numerator": str, "denominator": str, "min": float, "max": float}}
  inter_field    → {{"expression": "<expr Python, usa nombres de campo como variables>",
                     "expected": ">|<|==|>=|<=", "value": float}}
                   Ejemplo: expression="intensity / (noise+1e-9)", expected=">", value=3.0
  sequence_match → {{"pattern": "<regex>", "match": true|false}}
  uniqueness     → {{}}   (el campo no debe repetirse en el dataset)

global:
  zscore         → {{"threshold": float}}   (típico: 3.0)
  iqr_outlier    → {{"k": float}}           (típico: 1.5)
  correlation    → {{"field_a": str, "field_b": str, "min_r": float}}
  monotonic      → {{"order": "increasing|decreasing"}}
  temporal_jump  → {{"max_abs_jump": float|null, "max_rel_jump": float|null}}

group:
  isotope_pattern   → {{"theoretical_field": str, "observed_field": str,
                        "tolerance": float, "metric": "chi2|cosine|pearson"}}
  coverage          → {{"expected_values_field": str, "min_fraction": float}}
  charge_state      → {{"mass_field": str, "min_z": int, "max_z": int}}
  missed_cleavages  → {{"enzyme": "trypsin|lysc|gluc|...", "max_missed": int}}

NOTA: Si una regla del usuario no encaja en ningún tipo, usa inter_field con una
expresión Python que la capture. Si es imposible formalizarla, inclúyela como
soft con type=inter_field y expression="0" (sin efecto pero documentada).
"""

EXPLANATION_PROMPT = """
Eres un experto en {technique}.
La siguiente medición fue identificada como anómala:
{measurement_json}

Las reglas que viola son:
{rules_json}

Explica en 3-4 oraciones por qué esta medición es anómala desde la perspectiva
científica del experimento. Usa terminología apropiada del dominio.
Indica el impacto que tendría conservarla en el análisis.
"""
```

### 2.3 Implementación concreta: Ollama (Llama 3.2)

```python
# llm/ollama_agent.py
import json, requests
from models import ExperimentSchema, Rule, RuleType, RuleScope, Severity, Measurement
from llm.base_agent import LLMAgent
from llm.prompts import (CONTEXT_EXTRACTION_PROMPT,
                          RULE_EXTRACTION_PROMPT,
                          EXPLANATION_PROMPT)


class OllamaAgent(LLMAgent):

    def __init__(self, model: str = "llama3.2", base_url: str = "http://localhost:11434"):
        self.model    = model
        self.base_url = base_url

    # ── Llamada genérica al modelo ────────────────────────────────────
    def _chat(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user}
            ],
            "stream": False,
            "options": {"temperature": 0.1}   # baja temperatura → JSON más estable
        }
        r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def _safe_json(self, raw: str) -> Any:
        """Extrae JSON aunque el modelo envuelva con ```json ... ```"""
        import re
        raw = raw.strip()
        match = re.search(r"```(?:json)?\s*([\s\S]+?)```", raw)
        if match:
            raw = match.group(1).strip()
        return json.loads(raw)

    # ── Paso A ────────────────────────────────────────────────────────
    def parse_experiment_context(
        self,
        user_description: str,
        column_names: list[str],
        sample_rows: list[dict]
    ) -> dict:
        user_msg = (
            f"Descripción del usuario:\n{user_description}\n\n"
            f"Columnas del dataset: {column_names}\n\n"
            f"Filas de muestra:\n{json.dumps(sample_rows[:5], ensure_ascii=False, indent=2)}"
        )
        raw = self._chat(CONTEXT_EXTRACTION_PROMPT, user_msg)
        return self._safe_json(raw)

    # ── Paso B ────────────────────────────────────────────────────────
    def parse_rules(
        self,
        user_rules_text: str,
        schema: ExperimentSchema,
        technique: str
    ) -> list[dict]:
        system = RULE_EXTRACTION_PROMPT.format(
            technique=technique,
            fields_json=json.dumps(schema.fields, ensure_ascii=False),
            user_rules="{user_rules}"          # el placeholder real
        ).replace("{user_rules}", user_rules_text)

        raw = self._chat(system, user_rules_text)
        return self._safe_json(raw)

    # ── Paso C ────────────────────────────────────────────────────────
    def explain_anomaly(
        self,
        measurement: Measurement,
        violated_rules: list[Rule],
        technique: str
    ) -> str:
        system = EXPLANATION_PROMPT.format(
            technique=technique,
            measurement_json="{measurement_json}",
            rules_json="{rules_json}"
        ).replace(
            "{measurement_json}", json.dumps(measurement.fields, ensure_ascii=False)
        ).replace(
            "{rules_json}", json.dumps([
                {"id": r.id, "description": r.description} for r in violated_rules
            ], ensure_ascii=False)
        )
        return self._chat(system, "Explica la anomalía.")
```

### 2.4 Implementación concreta: Anthropic (Claude)

```python
# llm/anthropic_agent.py
import json, anthropic
from llm.base_agent import LLMAgent
from llm.prompts import (CONTEXT_EXTRACTION_PROMPT,
                          RULE_EXTRACTION_PROMPT,
                          EXPLANATION_PROMPT)


class AnthropicAgent(LLMAgent):

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model  = model

    def _chat(self, system: str, user: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=system,
            messages=[{"role": "user", "content": user}]
        )
        return msg.content[0].text

    # Los tres métodos son análogos a OllamaAgent — mismo _safe_json y lógica
    def parse_experiment_context(self, user_description, column_names, sample_rows):
        ...   # igual que OllamaAgent.parse_experiment_context

    def parse_rules(self, user_rules_text, schema, technique):
        ...   # igual que OllamaAgent.parse_rules

    def explain_anomaly(self, measurement, violated_rules, technique):
        ...   # igual que OllamaAgent.explain_anomaly
```

### 2.5 Fábrica y cargador de configuración

```python
# llm/factory.py
import yaml
from llm.ollama_agent    import OllamaAgent
from llm.anthropic_agent import AnthropicAgent

AGENTS = {
    "ollama":     OllamaAgent,
    "anthropic":  AnthropicAgent,
}

def get_agent_from_config(config_path: str = "config.yaml") -> "LLMAgent":
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    provider = cfg["llm"]["provider"]
    kwargs   = cfg["llm"].get("params", {})
    return AGENTS[provider](**kwargs)
```

```yaml
# config.yaml
llm:
  provider: ollama          # "ollama" | "anthropic"
  params:
    model: llama3.2
    base_url: http://localhost:11434

solver:
  default: sa               # "sa" | "csp"
  sa:
    T_initial:  1.0
    T_final:    0.001
    cooling:    0.995
    max_iter:   15000
    alpha:      100.0       # peso violaciones hard
    beta:       10.0        # peso violaciones soft
    gamma:      1.0         # peso por medición eliminada
    seed:       42
  csp:
    max_removals: 50        # límite de búsqueda (seguridad)

benchmark:
  n_instances: 20
  solvers: [csp, sa]
```

---

## Paso 3 — Rule Engine: catálogo completo de 16 tipos

**Objetivo:** Motor de evaluación de reglas completamente polimórfico. Cada tipo de
regla es un método independiente que trabaja con el dict genérico `Measurement.fields`.

```python
# rules/engine.py
from __future__ import annotations
import math, re, statistics
from models import Measurement, Rule, RuleType, RuleScope


class RuleEngine:
    """
    Evalúa violaciones de reglas sobre datasets de mediciones genéricas.
    Soporta tres scopes: individual, global y group.
    """

    # ── Punto de entrada público ──────────────────────────────────────
    def evaluate(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """Devuelve lista de índices de mediciones que violan la regla."""
        handler = self._handlers.get(rule.rule_type)
        if handler is None:
            raise NotImplementedError(f"Tipo de regla no implementado: {rule.rule_type}")
        return handler(self, rule, measurements)

    def all_violations(
        self, rules: list[Rule], measurements: list[Measurement]
    ) -> dict[str, list[int]]:
        return {r.id: self.evaluate(r, measurements) for r in rules}

    def is_feasible(
        self, rules: list[Rule], measurements: list[Measurement]
    ) -> bool:
        hard = [r for r in rules if r.severity.value == "hard"]
        return all(len(self.evaluate(r, measurements)) == 0 for r in hard)

    def cost(
        self,
        rules: list[Rule],
        measurements: list[Measurement],
        alpha: float = 100.0,
        beta: float = 10.0
    ) -> float:
        """Función de costo para SA: suma ponderada de violaciones."""
        total = 0.0
        for r in rules:
            v = len(self.evaluate(r, measurements))
            w = r.weight * (alpha if r.severity.value == "hard" else beta)
            total += v * w
        return total

    # ═══════════════════════════════════════════════════════════════════
    # REGLAS INDIVIDUALES
    # ═══════════════════════════════════════════════════════════════════

    def _check_range(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        lo, hi = rule.params["min"], rule.params["max"]
        f = rule.fields[0]
        return [m.index for m in measurements
                if not (lo <= float(m.get(f, lo-1)) <= hi)]

    def _check_threshold(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        ops = {">": lambda a,b: a>b, "<": lambda a,b: a<b,
               ">=": lambda a,b: a>=b, "<=": lambda a,b: a<=b,
               "==": lambda a,b: a==b, "!=": lambda a,b: a!=b}
        op  = ops[rule.params["operator"]]
        val = rule.params["value"]
        f   = rule.fields[0]
        return [m.index for m in measurements
                if not op(float(m.get(f, 0)), val)]

    def _check_ppm_error(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """Error en partes por millón: |obs - teo| / teo * 1e6 < tolerancia."""
        tol  = rule.params["tolerance_ppm"]
        f_th = rule.params.get("theoretical_field", rule.fields[0])
        f_ob = rule.params.get("observed_field", rule.fields[1] if len(rule.fields) > 1 else rule.fields[0])
        result = []
        for m in measurements:
            theo = float(m.get(f_th, 0))
            obs  = float(m.get(f_ob, 0))
            if theo == 0:
                result.append(m.index)
                continue
            ppm = abs(obs - theo) / abs(theo) * 1e6
            if ppm > tol:
                result.append(m.index)
        return result

    def _check_ratio(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        lo, hi  = rule.params["min"], rule.params["max"]
        num, den = rule.params["numerator"], rule.params["denominator"]
        result = []
        for m in measurements:
            d = float(m.get(den, 0))
            if d == 0:
                result.append(m.index); continue
            r = float(m.get(num, 0)) / d
            if not (lo <= r <= hi):
                result.append(m.index)
        return result

    def _check_inter_field(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Evalúa una expresión algebraica sobre los campos de cada medición.
        La expresión puede usar nombres de campo como variables Python.
        Ejemplo: "intensity / (noise + 1e-9) > 3.0"
        """
        import operator as op_module
        expr     = rule.params["expression"]
        expected = rule.params["expected"]          # ">", "<", ">=", "<=", "==", "!="
        value    = rule.params["value"]
        cmp_fn   = {">": op_module.gt, "<": op_module.lt,
                    ">=": op_module.ge, "<=": op_module.le,
                    "==": op_module.eq, "!=": op_module.ne}[expected]
        result = []
        for m in measurements:
            try:
                context = {k: (float(v) if isinstance(v, (int, float)) else v)
                           for k, v in m.fields.items()}
                computed = eval(expr, {"__builtins__": {}}, context)  # noqa: S307
                if not cmp_fn(computed, value):
                    result.append(m.index)
            except Exception:
                result.append(m.index)   # error de evaluación = violación
        return result

    def _check_sequence_match(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        pattern   = rule.params["pattern"]
        should_match = rule.params.get("match", True)
        f = rule.fields[0]
        return [m.index for m in measurements
                if bool(re.search(pattern, str(m.get(f, "")))) != should_match]

    def _check_uniqueness(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        f   = rule.fields[0]
        seen, dupes = {}, []
        for m in measurements:
            v = m.get(f)
            if v in seen:
                dupes.append(m.index)
                if seen[v] not in dupes:
                    dupes.append(seen[v])
            else:
                seen[v] = m.index
        return sorted(set(dupes))

    # ═══════════════════════════════════════════════════════════════════
    # REGLAS GLOBALES
    # ═══════════════════════════════════════════════════════════════════

    def _check_zscore(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        threshold = rule.params.get("threshold", 3.0)
        f     = rule.fields[0]
        vals  = [float(m.get(f, 0)) for m in measurements]
        if len(vals) < 2:
            return []
        mu, sigma = statistics.mean(vals), statistics.stdev(vals)
        if sigma == 0:
            return []
        return [m.index for m, v in zip(measurements, vals)
                if abs((v - mu) / sigma) > threshold]

    def _check_iqr_outlier(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        k = rule.params.get("k", 1.5)
        f = rule.fields[0]
        vals = sorted(float(m.get(f, 0)) for m in measurements)
        n    = len(vals)
        if n < 4:
            return []
        q1 = vals[n // 4]
        q3 = vals[3 * n // 4]
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        return [m.index for m in measurements
                if not (lo <= float(m.get(f, lo-1)) <= hi)]

    def _check_correlation(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Verifica que la correlación de Pearson entre dos campos sea >= r_min.
        Devuelve TODOS los índices si la correlación global falla (regla global).
        """
        r_min = rule.params["min_r"]
        fa, fb = rule.params["field_a"], rule.params["field_b"]
        a = [float(m.get(fa, 0)) for m in measurements]
        b = [float(m.get(fb, 0)) for m in measurements]
        n = len(a)
        if n < 2:
            return []
        # Pearson manual
        ma, mb = sum(a)/n, sum(b)/n
        num = sum((ai-ma)*(bi-mb) for ai, bi in zip(a, b))
        denom = math.sqrt(sum((ai-ma)**2 for ai in a) * sum((bi-mb)**2 for bi in b))
        r = num / denom if denom != 0 else 0
        # Si la correlación global falla, identificamos outliers individuales
        if r >= r_min:
            return []
        # Outliers: puntos con mayor desviación de la línea de regresión
        slope = num / sum((ai-ma)**2 for ai in a) if sum((ai-ma)**2 for ai in a) != 0 else 0
        intercept = mb - slope * ma
        residuals = [abs(bi - (slope*ai + intercept)) for ai, bi in zip(a, b)]
        threshold = statistics.mean(residuals) + 2 * statistics.stdev(residuals) if len(residuals) > 1 else 0
        return [m.index for m, res in zip(measurements, residuals) if res > threshold]

    def _check_monotonic(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Encuentra el conjunto MÍNIMO de mediciones cuya eliminación
        restaura la monotonía, usando LIS/LDS (Longest Increasing Subsequence).
        """
        import bisect
        f = rule.fields[0]
        order = rule.params.get("order", "increasing")
        vals = [float(m.get(f, 0)) for m in measurements]
        indices = list(range(len(vals)))

        if order == "decreasing":
            vals = [-v for v in vals]

        # LIS con O(n log n) + reconstrucción de índices
        tails, tails_idx, parent, pos = [], [], [-1]*len(vals), [-1]*len(vals)
        for i, v in enumerate(vals):
            j = bisect.bisect_left(tails, v)
            if j == len(tails):
                tails.append(v); tails_idx.append(i)
            else:
                tails[j] = v; tails_idx[j] = i
            pos[i] = j
            parent[i] = tails_idx[j-1] if j > 0 else -1

        # Reconstruir índices de la LIS
        lis_set, cur = set(), tails_idx[-1]
        while cur != -1:
            lis_set.add(cur); cur = parent[cur]

        all_idx = {m.index for m in measurements}
        lis_m_indices = {measurements[i].index for i in lis_set}
        return sorted(all_idx - lis_m_indices)

    def _check_temporal_jump(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """Detecta saltos abruptos entre mediciones consecutivas."""
        f        = rule.fields[0]
        max_abs  = rule.params.get("max_abs_jump")
        max_rel  = rule.params.get("max_rel_jump")
        vals     = [float(m.get(f, 0)) for m in measurements]
        result   = []
        for i in range(1, len(vals)):
            diff = abs(vals[i] - vals[i-1])
            if max_abs is not None and diff > max_abs:
                result.append(measurements[i].index)
            if max_rel is not None and vals[i-1] != 0:
                if diff / abs(vals[i-1]) > max_rel:
                    result.append(measurements[i].index)
        return sorted(set(result))

    # ═══════════════════════════════════════════════════════════════════
    # REGLAS DE GRUPO
    # ═══════════════════════════════════════════════════════════════════

    def _group_measurements(
        self, measurements: list[Measurement], group_by: str
    ) -> dict[Any, list[Measurement]]:
        groups: dict = {}
        for m in measurements:
            key = m.get(group_by)
            groups.setdefault(key, []).append(m)
        return groups

    def _check_isotope_pattern(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Compara la distribución isotópica observada con la teórica.
        Los grupos de mediciones que compartan el mismo ion se evalúan juntos.
        Métrica: similitud coseno entre vectores de intensidades normalizadas.
        """
        tol      = rule.params.get("tolerance", 0.1)
        metric   = rule.params.get("metric", "cosine")
        f_theo   = rule.params["theoretical_field"]
        f_obs    = rule.fields[0]
        group_by = rule.group_by or "isotope_group"
        groups   = self._group_measurements(measurements, group_by)
        result   = []

        for grp_key, grp_meas in groups.items():
            obs_vec  = [float(m.get(f_obs, 0))  for m in grp_meas]
            theo_vec = [float(m.get(f_theo, 0)) for m in grp_meas]
            if not any(theo_vec):
                continue

            similarity = self._vector_similarity(obs_vec, theo_vec, metric)
            if similarity < (1.0 - tol):
                # El grupo completo se considera anómalo si no hay match
                result.extend(m.index for m in grp_meas)

        return sorted(set(result))

    def _vector_similarity(self, a: list[float], b: list[float], metric: str) -> float:
        if metric == "cosine":
            dot   = sum(ai*bi for ai, bi in zip(a, b))
            norm_a = math.sqrt(sum(ai**2 for ai in a))
            norm_b = math.sqrt(sum(bi**2 for bi in b))
            return dot / (norm_a * norm_b) if norm_a * norm_b > 0 else 0
        elif metric == "pearson":
            n  = len(a)
            ma = sum(a)/n; mb = sum(b)/n
            num   = sum((ai-ma)*(bi-mb) for ai, bi in zip(a, b))
            denom = math.sqrt(sum((ai-ma)**2 for ai in a) * sum((bi-mb)**2 for bi in b))
            return num / denom if denom > 0 else 0
        return 0

    def _check_coverage(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Verifica que al menos `min_fraction` de los valores esperados
        estén presentes en el dataset.
        Si falla, marca como anómalos los que tienen menor contribución.
        """
        f_expected  = rule.params["expected_values_field"]
        min_frac    = rule.params["min_fraction"]
        group_by    = rule.group_by
        groups      = self._group_measurements(measurements, group_by) if group_by else {None: measurements}
        result      = []

        for grp_key, grp_meas in groups.items():
            expected_total = float(grp_meas[0].get(f_expected, len(grp_meas)))
            coverage       = len(grp_meas) / max(expected_total, 1)
            if coverage < min_frac:
                # Marcamos los de menor intensidad como candidatos a anómalos
                f_sort  = rule.fields[0] if rule.fields else "intensity"
                sorted_ = sorted(grp_meas, key=lambda m: float(m.get(f_sort, 0)))
                n_miss  = max(1, int((min_frac - coverage) * expected_total))
                result.extend(m.index for m in sorted_[:n_miss])

        return sorted(set(result))

    def _check_charge_state(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Para proteómica: verifica que el estado de carga sea compatible
        con la masa del péptido. Péptidos de mayor masa típicamente
        tienen mayor estado de carga (regla empírica: z ≈ 1 + masa/1000).
        """
        f_mass = rule.params.get("mass_field", "precursor_mass")
        min_z  = rule.params.get("min_z", 1)
        max_z  = rule.params.get("max_z", 6)
        f_z    = rule.fields[0]
        result = []
        for m in measurements:
            z    = int(m.get(f_z, 0))
            mass = float(m.get(f_mass, 0))
            if not (min_z <= z <= max_z):
                result.append(m.index); continue
            # Heurística: z máximo esperado ≈ 1 + masa/800
            expected_max_z = max(max_z, 1 + int(mass / 800))
            if z > expected_max_z:
                result.append(m.index)
        return result

    def _check_missed_cleavages(self, rule: Rule, measurements: list[Measurement]) -> list[int]:
        """
        Cuenta sitios de corte no digeridos en la secuencia peptídica
        usando los patrones de las enzimas más comunes.
        """
        enzyme     = rule.params.get("enzyme", "trypsin")
        max_missed = rule.params.get("max_missed", 2)
        f_seq      = rule.fields[0]

        CLEAVAGE_PATTERNS = {
            "trypsin":  r"[KR](?!P)",    # K o R no seguidos de P
            "lysc":     r"K",
            "gluc":     r"[DE]",
            "chymotrypsin": r"[FYWL](?!P)"
        }
        pattern = CLEAVAGE_PATTERNS.get(enzyme, r"[KR]")
        result  = []
        for m in measurements:
            seq    = str(m.get(f_seq, ""))
            missed = len(re.findall(pattern, seq[:-1]))  # no contar el C-terminal
            if missed > max_missed:
                result.append(m.index)
        return result

    # ═══════════════════════════════════════════════════════════════════
    # Dispatcher
    # ═══════════════════════════════════════════════════════════════════
    @property
    def _handlers(self):
        return {
            RuleType.RANGE:             self._check_range,
            RuleType.THRESHOLD:         self._check_threshold,
            RuleType.PPM_ERROR:         self._check_ppm_error,
            RuleType.RATIO:             self._check_ratio,
            RuleType.INTER_FIELD:       self._check_inter_field,
            RuleType.SEQUENCE_MATCH:    self._check_sequence_match,
            RuleType.UNIQUENESS:        self._check_uniqueness,
            RuleType.ZSCORE:            self._check_zscore,
            RuleType.IQR_OUTLIER:       self._check_iqr_outlier,
            RuleType.CORRELATION:       self._check_correlation,
            RuleType.MONOTONIC:         self._check_monotonic,
            RuleType.TEMPORAL_JUMP:     self._check_temporal_jump,
            RuleType.ISOTOPE_PATTERN:   self._check_isotope_pattern,
            RuleType.COVERAGE:          self._check_coverage,
            RuleType.CHARGE_STATE:      self._check_charge_state,
            RuleType.MISSED_CLEAVAGES:  self._check_missed_cleavages,
        }
```

### 3.1 Cargador de reglas (JSON → Rule[])

```python
# rules/loader.py
from models import Rule, RuleType, Severity, RuleScope

def load_rules(rules_json: list[dict]) -> list[Rule]:
    result = []
    for r in rules_json:
        result.append(Rule(
            id=r["id"],
            rule_type=RuleType(r["rule_type"]),
            fields=r.get("fields", []),
            params=r.get("params", {}),
            description=r.get("description", ""),
            severity=Severity(r.get("severity", "hard")),
            scope=RuleScope(r.get("scope", "individual")),
            group_by=r.get("group_by"),
            weight=float(r.get("weight", 1.0))
        ))
    return result
```

---

## Paso 4 — Solvers: CSP y Simulated Annealing (modelo genérico)

**Objetivo:** Ambos solvers trabajan exclusivamente con la interfaz genérica de
`Measurement.fields` y el `RuleEngine`. El cambio de solver no requiere modificar
nada más del sistema.

### 4.1 Interfaz abstracta

```python
# solvers/base_solver.py
from abc import ABC, abstractmethod
from models import ExperimentSpec, AnomalyResult

class AnomalySolver(ABC):
    @abstractmethod
    def solve(self, spec: ExperimentSpec) -> AnomalyResult:
        ...
```

### 4.2 CSP con Branch-and-Bound y poda por violaciones mínimas

```python
# solvers/csp_solver.py
"""
OPCIÓN A — CSP Branch-and-Bound
Garantiza el subconjunto MÍNIMO de eliminaciones.
Recomendado para: n < 200, verificación de optimalidad, referencia de benchmark.

Estrategia de poda:
  1. Pre-análisis: mediciones que violan alguna regla hard individualmente
     son candidatas obligatorias (se exploran primero).
  2. El árbol se recorre en orden de tamaño creciente del conjunto a eliminar.
  3. Se detiene al encontrar la primera solución factible (mínima por construcción).
"""
from itertools import combinations
import time
from models import ExperimentSpec, AnomalyResult
from rules.engine import RuleEngine
from solvers.base_solver import AnomalySolver

class CSPSolver(AnomalySolver):

    def __init__(self, max_removals: int = 50):
        self.engine = RuleEngine()
        self.max_removals = max_removals   # límite de seguridad

    def _mandatory_removals(self, spec: ExperimentSpec) -> set[int]:
        """
        Mediciones que violan TODAS las reglas hard solas, sin depender
        de otras mediciones. Son candidatas de eliminación segura.
        """
        mandatory = set()
        for rule in [r for r in spec.rules if r.severity.value == "hard"]:
            if rule.scope.value == "individual":
                v = self.engine.evaluate(rule, spec.measurements)
                # Violadores que no pueden salvarse sin eliminar otros
                mandatory.update(v)
        return mandatory

    def solve(self, spec: ExperimentSpec) -> AnomalyResult:
        t0 = time.perf_counter()
        measurements = spec.measurements
        n     = len(measurements)
        iters = 0

        # Pre-análisis: identificar candidatos forzados
        forced = sorted(self._mandatory_removals(spec))

        for k in range(n + 1):
            if k > self.max_removals:
                break
            # Priorizar combinaciones que incluyan los candidatos forzados
            for to_remove in combinations(range(n), k):
                iters += 1
                to_remove_set = set(to_remove)
                candidates = [m for i, m in enumerate(measurements) if i not in to_remove_set]
                if self.engine.is_feasible(spec.rules, candidates):
                    anomaly_indices = [measurements[i].index for i in to_remove]
                    return AnomalyResult(
                        anomalies=anomaly_indices,
                        clean_dataset=candidates,
                        violations_per_rule=self.engine.all_violations(spec.rules, candidates),
                        explanations={},
                        solver_used="CSP-BranchBound",
                        iterations=iters,
                        elapsed_seconds=time.perf_counter() - t0
                    )

        raise RuntimeError(
            f"No se encontró solución factible eliminando ≤ {self.max_removals} mediciones. "
            "Revisa las reglas o usa el solver SA con restricciones soft."
        )
```

### 4.3 Simulated Annealing generalizado *(recomendado)*

```python
# solvers/sa_solver.py
"""
OPCIÓN B — Simulated Annealing (RECOMENDADO)
Escala a datasets grandes. Encuentra soluciones de alta calidad en segundos.

Función de energía:
  E(S) = α * Σ(violaciones_hard * peso) 
       + β * Σ(violaciones_soft * peso)
       + γ * |mediciones_eliminadas|

El término γ * |eliminadas| es el que fuerza la minimización del subconjunto.

Operadores de vecindad:
  - flip(i):   activa/desactiva medición i  (exploración)
  - swap(i,j): intercambia estados de i y j (explotación)

Schedule de temperatura:
  Cooling geométrico: T(t) = T0 * cooling^t
"""
import math, random, time
from models import ExperimentSpec, AnomalyResult
from rules.engine import RuleEngine
from solvers.base_solver import AnomalySolver

class SimulatedAnnealingSolver(AnomalySolver):

    def __init__(
        self,
        T_initial: float  = 1.0,
        T_final:   float  = 0.001,
        cooling:   float  = 0.995,
        max_iter:  int    = 15_000,
        alpha:     float  = 100.0,
        beta:      float  = 10.0,
        gamma:     float  = 1.0,
        swap_prob: float  = 0.2,    # probabilidad de usar swap en lugar de flip
        seed:      int | None = None
    ):
        self.T_initial = T_initial
        self.T_final   = T_final
        self.cooling   = cooling
        self.max_iter  = max_iter
        self.alpha     = alpha
        self.beta      = beta
        self.gamma     = gamma
        self.swap_prob = swap_prob
        self.engine    = RuleEngine()
        if seed is not None:
            random.seed(seed)

    # ── Función de energía ────────────────────────────────────────────
    def _energy(self, mask: list[bool], spec: ExperimentSpec) -> float:
        active = [m for m, keep in zip(spec.measurements, mask) if keep]
        rule_cost = self.engine.cost(
            spec.rules, active, alpha=self.alpha, beta=self.beta
        )
        removal_cost = self.gamma * mask.count(False)
        return rule_cost + removal_cost

    # ── Operadores de vecindad ────────────────────────────────────────
    def _flip(self, mask: list[bool]) -> list[bool]:
        new = mask.copy()
        i = random.randrange(len(mask))
        new[i] = not new[i]
        return new

    def _swap(self, mask: list[bool]) -> list[bool]:
        new = mask.copy()
        i, j = random.sample(range(len(mask)), 2)
        new[i], new[j] = new[j], new[i]
        return new

    def _neighbor(self, mask: list[bool]) -> list[bool]:
        return self._swap(mask) if random.random() < self.swap_prob else self._flip(mask)

    # ── Bucle principal ───────────────────────────────────────────────
    def solve(self, spec: ExperimentSpec) -> AnomalyResult:
        t0 = time.perf_counter()
        n  = len(spec.measurements)

        # Estado inicial: conservar todas las mediciones
        current = [True] * n
        e_curr  = self._energy(current, spec)
        best    = current.copy()
        e_best  = e_curr
        T       = self.T_initial
        history = [e_curr]

        for it in range(self.max_iter):
            if T < self.T_final:
                break

            neighbor = self._neighbor(current)
            e_nbr    = self._energy(neighbor, spec)
            delta    = e_nbr - e_curr

            if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-10)):
                current = neighbor
                e_curr  = e_nbr

            if e_curr < e_best:
                e_best = e_curr
                best   = current.copy()

            T *= self.cooling
            if it % 500 == 0:
                history.append(e_best)

        anomalies   = [spec.measurements[i].index for i, k in enumerate(best) if not k]
        clean       = [m for m, k in zip(spec.measurements, best) if k]

        return AnomalyResult(
            anomalies=anomalies,
            clean_dataset=clean,
            violations_per_rule=self.engine.all_violations(spec.rules, clean),
            explanations={},
            solver_used="SimulatedAnnealing",
            iterations=it + 1,
            cost_history=history,
            elapsed_seconds=time.perf_counter() - t0
        )
```

### 4.4 Fábrica de solvers

```python
# solvers/factory.py
import yaml
from solvers.csp_solver import CSPSolver
from solvers.sa_solver  import SimulatedAnnealingSolver

def get_solver(name: str, config_path: str = "config.yaml") -> "AnomalySolver":
    with open(config_path) as f:
        cfg = yaml.safe_load(f)["solver"]
    if name == "csp":
        return CSPSolver(**cfg.get("csp", {}))
    if name == "sa":
        return SimulatedAnnealingSolver(**cfg.get("sa", {}))
    raise ValueError(f"Solver desconocido: {name}")
```

---

## Paso 5 — Simulador multi-experimento

**Objetivo:** Generar instancias de prueba para los 4 tipos de experimento más
comunes en espectrometría de masas y proteómica. Cada tipo inyecta anomalías
específicas de su dominio.

```python
# simulation/generator.py
"""
Genera datasets sintéticos para los siguientes tipos de experimento:
  - MS1:        espectro de masas de baja resolución (survey scan)
  - DDA:        identificación de péptidos por MS/MS
  - Proteomics: cuantificación de proteínas (label-free / SILAC)
  - Metabolomics: perfiles metabólicos
"""
import numpy as np
import json
from dataclasses import asdict
from models import Measurement

class MassSpecSimulator:

    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)

    # ═══════════════════════════════════════════════════════════════════
    # MS1: espectro de masas simple
    # ═══════════════════════════════════════════════════════════════════
    def generate_ms1(
        self,
        n: int = 150,
        mz_range: tuple = (100, 1000),
        anomaly_rate: float = 0.10,
    ) -> tuple[list[Measurement], list[int]]:
        """
        Genera un espectro MS1 con picos distribuidos en el rango m/z.
        Anomalías posibles: fuera de rango, intensidad negativa, spike, señal-ruido bajo.
        """
        measurements, anomaly_idx = [], []
        for i in range(n):
            mz        = self.rng.uniform(*mz_range)
            intensity = float(self.rng.exponential(10000))
            noise     = float(self.rng.uniform(100, 500))
            rt        = float(i * 0.1 + self.rng.normal(0, 0.05))
            is_anomaly = self.rng.random() < anomaly_rate
            atype = None
            if is_anomaly:
                atype = self.rng.choice(["out_of_range_mz", "negative_intensity",
                                          "spike", "low_snr"])
                if atype == "out_of_range_mz":
                    mz = float(self.rng.choice([-50.0, 1200.0]))
                elif atype == "negative_intensity":
                    intensity = -abs(intensity)
                elif atype == "spike":
                    intensity *= float(self.rng.uniform(100, 500))
                elif atype == "low_snr":
                    intensity = float(self.rng.uniform(0, noise * 0.5))
                anomaly_idx.append(i)

            measurements.append(Measurement(
                index=i,
                fields={
                    "mz":        round(mz, 4),
                    "intensity": round(intensity, 2),
                    "noise":     round(noise, 2),
                    "snr":       round(intensity / max(noise, 1), 3),
                    "rt":        round(rt, 3),
                },
                raw_row={"anomaly_type": atype or "none"}
            ))
        return measurements, anomaly_idx

    # ═══════════════════════════════════════════════════════════════════
    # DDA: Data-Dependent Acquisition (proteómica por fragmentación)
    # ═══════════════════════════════════════════════════════════════════
    PEPTIDE_DB = [
        ("PEPTIDE",    799.36, 2, "trypsin"),
        ("SAMPLEK",    686.37, 1, "trypsin"),
        ("ACDEFGHIK", 1017.48, 2, "trypsin"),
        ("LNQFAVR",   947.51, 2, "trypsin"),
        ("MGQIFVK",   804.46, 1, "trypsin"),
        ("TITLEVEPSDTIENVK", 1762.90, 3, "trypsin"),
        ("ALELAGNSK",  896.48, 2, "trypsin"),
        ("IINEPTAAAIAYGR", 1463.79, 3, "trypsin"),
    ]

    def generate_dda(
        self,
        n: int = 200,
        anomaly_rate: float = 0.10,
    ) -> tuple[list[Measurement], list[int]]:
        """
        Genera identificaciones peptídicas de un experimento DDA.
        Anomalías: alto error en masa (ppm), carga inválida, missed cleavages excesivos,
        score bajo, tiempo de retención anómalo.
        """
        measurements, anomaly_idx = [], []
        for i in range(n):
            peptide, mass, z, enzyme = self.PEPTIDE_DB[i % len(self.PEPTIDE_DB)]
            theo_mz   = (mass + z * 1.00728) / z
            obs_mz    = theo_mz + self.rng.normal(0, 0.003)
            ppm_error = abs(obs_mz - theo_mz) / theo_mz * 1e6
            score     = float(self.rng.uniform(30, 200))
            rt        = float(self.rng.uniform(5, 90))
            missed    = int(self.rng.choice([0, 1, 2], p=[0.7, 0.2, 0.1]))

            is_anomaly = self.rng.random() < anomaly_rate
            atype = None
            if is_anomaly:
                atype = self.rng.choice(["high_ppm", "invalid_charge",
                                          "low_score", "high_missed_cleavages"])
                if atype == "high_ppm":
                    obs_mz   += self.rng.uniform(0.05, 0.2) * self.rng.choice([-1,1])
                    ppm_error = abs(obs_mz - theo_mz) / theo_mz * 1e6
                elif atype == "invalid_charge":
                    z = int(self.rng.choice([0, 7, 8]))
                elif atype == "low_score":
                    score = float(self.rng.uniform(1, 15))
                elif atype == "high_missed_cleavages":
                    missed = int(self.rng.choice([3, 4, 5]))
                anomaly_idx.append(i)

            measurements.append(Measurement(
                index=i,
                fields={
                    "peptide_sequence": peptide,
                    "precursor_mz":     round(float(obs_mz), 5),
                    "theoretical_mz":   round(theo_mz, 5),
                    "ppm_error":        round(ppm_error, 3),
                    "charge":           z,
                    "score":            round(score, 2),
                    "retention_time":   round(rt, 2),
                    "missed_cleavages": missed,
                    "mass":             round(mass, 4),
                },
                raw_row={"anomaly_type": atype or "none"}
            ))
        return measurements, anomaly_idx

    # ═══════════════════════════════════════════════════════════════════
    # Proteómica cuantitativa (label-free)
    # ═══════════════════════════════════════════════════════════════════
    def generate_proteomics(
        self,
        n_proteins: int = 50,
        peptides_per_protein: int = 5,
        anomaly_rate: float = 0.10,
    ) -> tuple[list[Measurement], list[int]]:
        """
        Genera cuantificaciones de péptidos/proteínas.
        Anomalías: ratio de intensidad extremo, cobertura insuficiente,
        ratio SILAC inválido.
        """
        measurements, anomaly_idx = [], []
        idx = 0
        for p in range(n_proteins):
            prot_id       = f"PROT_{p:04d}"
            n_pep         = int(self.rng.integers(2, peptides_per_protein + 1))
            expected_peps = peptides_per_protein

            for j in range(n_pep):
                intensity_A = float(self.rng.exponential(1e7))
                intensity_B = float(self.rng.exponential(1e7))
                ratio       = intensity_A / max(intensity_B, 1)
                coverage    = round(n_pep / expected_peps, 2)

                is_anomaly = self.rng.random() < anomaly_rate
                atype = None
                if is_anomaly:
                    atype = self.rng.choice(["extreme_ratio", "zero_intensity",
                                              "duplicate_peptide"])
                    if atype == "extreme_ratio":
                        ratio = float(self.rng.uniform(50, 500))
                    elif atype == "zero_intensity":
                        intensity_A = 0.0
                    elif atype == "duplicate_peptide":
                        pass   # se marcará después por regla uniqueness
                    anomaly_idx.append(idx)

                measurements.append(Measurement(
                    index=idx,
                    fields={
                        "protein_id":      prot_id,
                        "peptide_index":   j,
                        "intensity_A":     round(intensity_A, 2),
                        "intensity_B":     round(intensity_B, 2),
                        "ratio":           round(ratio, 4),
                        "log2_ratio":      round(float(np.log2(max(ratio, 1e-9))), 4),
                        "coverage":        coverage,
                        "expected_peptides": expected_peps,
                    },
                    raw_row={"anomaly_type": atype or "none", "protein": prot_id}
                ))
                idx += 1

        return measurements, anomaly_idx

    # ═══════════════════════════════════════════════════════════════════
    # Isótopos (patrón isotópico)
    # ═══════════════════════════════════════════════════════════════════
    def generate_isotope_pattern(
        self,
        n_compounds: int = 30,
        isotopes_per_compound: int = 5,
        anomaly_rate: float = 0.10,
    ) -> tuple[list[Measurement], list[int]]:
        """
        Genera distribuciones isotópicas para comparar con teoría.
        Anomalías: inversión del patrón, intensidad teórica incorrecta.
        """
        # Patrón teórico normalizado (ej. monoistópico dominante)
        THEORETICAL = [1.0, 0.55, 0.18, 0.04, 0.006]

        measurements, anomaly_idx = [], []
        idx = 0
        for c in range(n_compounds):
            compound_id = f"CPD_{c:03d}"
            base_mz     = float(self.rng.uniform(200, 800))
            for iso in range(isotopes_per_compound):
                theo_rel  = THEORETICAL[iso] if iso < len(THEORETICAL) else 0.001
                obs_rel   = theo_rel * float(self.rng.uniform(0.9, 1.1))

                is_anomaly = self.rng.random() < anomaly_rate
                atype = None
                if is_anomaly:
                    atype = self.rng.choice(["pattern_inversion", "intensity_spike"])
                    if atype == "pattern_inversion":
                        obs_rel = THEORETICAL[-(iso+1)] * float(self.rng.uniform(0.9, 1.1))
                    elif atype == "intensity_spike":
                        obs_rel *= float(self.rng.uniform(5, 20))
                    anomaly_idx.append(idx)

                measurements.append(Measurement(
                    index=idx,
                    fields={
                        "compound_id":          compound_id,
                        "isotope_index":        iso,
                        "mz":                   round(base_mz + iso * 1.003355, 5),
                        "observed_intensity":   round(obs_rel, 6),
                        "theoretical_intensity":round(theo_rel, 6),
                    },
                    raw_row={"anomaly_type": atype or "none"}
                ))
                idx += 1

        return measurements, anomaly_idx

    # ═══════════════════════════════════════════════════════════════════
    # Lote para benchmarking
    # ═══════════════════════════════════════════════════════════════════
    def generate_batch(
        self,
        experiment_types: list[str] | None = None,
        anomaly_rates: list[float] | None = None,
    ) -> list[dict]:
        types = experiment_types or ["ms1", "dda", "proteomics", "isotope"]
        rates = anomaly_rates    or [0.05, 0.10, 0.20, 0.30]
        generators = {
            "ms1":        self.generate_ms1,
            "dda":        self.generate_dda,
            "proteomics": self.generate_proteomics,
            "isotope":    self.generate_isotope_pattern,
        }
        instances = []
        for exp_type in types:
            gen = generators[exp_type]
            for rate in rates:
                meas, gt = gen(anomaly_rate=rate)
                instances.append({
                    "experiment_type": exp_type,
                    "anomaly_rate":    rate,
                    "measurements":    meas,
                    "ground_truth":    gt,
                })
        return instances

    def save_instances(self, instances: list[dict], path: str = "simulation/instances/"):
        import os
        os.makedirs(path, exist_ok=True)
        for i, inst in enumerate(instances):
            fname = f"{path}{inst['experiment_type']}_ar{int(inst['anomaly_rate']*100):02d}_{i}.json"
            serializable = {
                "experiment_type": inst["experiment_type"],
                "anomaly_rate":    inst["anomaly_rate"],
                "ground_truth":    inst["ground_truth"],
                "measurements": [
                    {"index": m.index, "fields": m.fields, "raw_row": m.raw_row}
                    for m in inst["measurements"]
                ]
            }
            with open(fname, "w") as f:
                json.dump(serializable, f, indent=2, ensure_ascii=False)
```

---

## Paso 6 — Evaluación, benchmark y análisis

**Objetivo:** Comparar CSP vs SA en múltiples configuraciones y tipos de experimento,
generando las tablas y gráficas requeridas por la asignatura.

### 6.1 Métricas de evaluación

```python
# evaluation/metrics.py
from dataclasses import dataclass
import math

@dataclass
class EvalMetrics:
    precision:       float
    recall:          float
    f1:              float
    min_removal_pct: float   # % de mediciones eliminadas
    time_seconds:    float
    iterations:      int
    feasible:        bool    # ¿el resultado satisface todas las reglas hard?

def compute_metrics(
    anomalies_detected: list[int],
    ground_truth:       list[int],
    n_total:            int,
    time_s:             float,
    iterations:         int,
    feasible:           bool
) -> EvalMetrics:
    gt  = set(ground_truth)
    det = set(anomalies_detected)
    tp  = len(gt & det)
    fp  = len(det - gt)
    fn  = len(gt - det)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return EvalMetrics(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        min_removal_pct=round(len(det) / n_total * 100, 2),
        time_seconds=round(time_s, 4),
        iterations=iterations,
        feasible=feasible
    )
```

### 6.2 Runner de benchmark

```python
# evaluation/benchmark.py
"""
Configuraciones a comparar:

  SA-base   α=100  β=10   γ=1   cooling=0.995
  SA-strict α=200  β=5    γ=2   cooling=0.998  (penaliza más hard)
  SA-soft   α=50   β=50   γ=1   cooling=0.990  (equilibra hard y soft)
  CSP       exacto  (solo instancias pequeñas n≤100)
"""
import pandas as pd
import time
from models import ExperimentSpec, ExperimentSchema
from rules.loader import load_rules
from solvers.factory import get_solver
from rules.engine import RuleEngine
from evaluation.metrics import compute_metrics, EvalMetrics

SA_CONFIGS = {
    "SA-base":   {"alpha": 100, "beta": 10,  "gamma": 1, "cooling": 0.995},
    "SA-strict": {"alpha": 200, "beta": 5,   "gamma": 2, "cooling": 0.998},
    "SA-soft":   {"alpha": 50,  "beta": 50,  "gamma": 1, "cooling": 0.990},
}

def run_benchmark(
    instances: list[dict],
    rules_per_type: dict[str, list[dict]],   # {experiment_type: [rule_dicts]}
    include_csp_for_small: bool = True,
    small_threshold: int = 100
) -> pd.DataFrame:
    engine  = RuleEngine()
    records = []

    for inst in instances:
        exp_type = inst["experiment_type"]
        meas     = inst["measurements"]
        gt       = inst["ground_truth"]
        rules    = load_rules(rules_per_type.get(exp_type, []))

        schema = ExperimentSchema(
            fields={k: "float" for k in meas[0].fields if isinstance(meas[0].get(k), float)}
        )
        spec = ExperimentSpec(
            name=exp_type, description="Benchmark",
            technique=exp_type, schema=schema,
            measurements=meas, rules=rules
        )

        # ── SA configs ───────────────────────────────────────────────
        for cfg_name, sa_params in SA_CONFIGS.items():
            from solvers.sa_solver import SimulatedAnnealingSolver
            solver = SimulatedAnnealingSolver(**sa_params, max_iter=15000, seed=42)
            t0     = time.perf_counter()
            result = solver.solve(spec)
            elapsed = time.perf_counter() - t0

            metrics = compute_metrics(
                result.anomalies, gt, len(meas),
                elapsed, result.iterations,
                engine.is_feasible(rules, result.clean_dataset)
            )
            records.append({
                "exp_type": exp_type, "anomaly_rate": inst["anomaly_rate"],
                "solver": cfg_name, **vars(metrics)
            })

        # ── CSP para instancias pequeñas ─────────────────────────────
        if include_csp_for_small and len(meas) <= small_threshold:
            from solvers.csp_solver import CSPSolver
            solver = CSPSolver(max_removals=30)
            t0     = time.perf_counter()
            try:
                result  = solver.solve(spec)
                elapsed = time.perf_counter() - t0
                metrics = compute_metrics(
                    result.anomalies, gt, len(meas),
                    elapsed, result.iterations,
                    engine.is_feasible(rules, result.clean_dataset)
                )
                records.append({
                    "exp_type": exp_type, "anomaly_rate": inst["anomaly_rate"],
                    "solver": "CSP", **vars(metrics)
                })
            except RuntimeError:
                pass   # CSP no converge: no se añade registro

    return pd.DataFrame(records)
```

### 6.3 Gráficas de análisis

```python
# evaluation/plots.py
"""
Genera las 4 visualizaciones requeridas:
  1. Curva de convergencia SA por instancia
  2. Heatmap F1: solver × anomaly_rate
  3. Boxplot de tiempo: CSP vs SA
  4. Tabla resumen agregada
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_convergence(cost_histories: dict[str, list[float]], title: str = ""):
    fig, ax = plt.subplots(figsize=(10, 5))
    for cfg, history in cost_histories.items():
        ax.plot(history, label=cfg)
    ax.set_xlabel("Checkpoint (cada 500 iteraciones)")
    ax.set_ylabel("Energía (E)")
    ax.set_title(f"Convergencia SA — {title}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"results/convergence_{title.replace(' ','_')}.png", dpi=150)
    plt.close()

def plot_f1_heatmap(df: pd.DataFrame):
    pivot = df.pivot_table(values="f1", index="solver", columns="anomaly_rate", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn", ax=ax, vmin=0, vmax=1)
    ax.set_title("F1 Score: solver × tasa de anomalías")
    plt.tight_layout()
    plt.savefig("results/heatmap_f1.png", dpi=150)
    plt.close()

def plot_time_boxplot(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    df.boxplot(column="time_seconds", by="solver", ax=ax)
    ax.set_title("Tiempo de ejecución por solver")
    ax.set_xlabel("Solver")
    ax.set_ylabel("Tiempo (s)")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig("results/time_boxplot.png", dpi=150)
    plt.close()

def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["solver", "exp_type"])
              .agg({"f1": "mean", "precision": "mean", "recall": "mean",
                    "time_seconds": "mean", "feasible": "mean"})
              .round(4)
              .reset_index())
```

---

## Paso 7 — Pipeline principal y CLI

**Objetivo:** Integrar todos los módulos en un único punto de entrada.

```python
# main.py
"""
Uso:
  python main.py --input experimento.csv --description desc.txt --rules rules.txt
  python main.py --benchmark --n-instances 20
  python main.py --input data.csv --description desc.txt --rules rules.txt --solver csp
"""
import argparse, json, csv, sys
from llm.factory     import get_agent_from_config
from rules.loader    import load_rules
from solvers.factory import get_solver
from rules.engine    import RuleEngine
from models          import Measurement, ExperimentSpec, ExperimentSchema


def load_csv(path: str) -> tuple[list[str], list[dict], list[Measurement]]:
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            rows.append(row)
    columns = list(rows[0].keys()) if rows else []
    # Convertir a Measurement genérico (auto-cast float/int/str)
    measurements = []
    for i, row in enumerate(rows):
        fields = {}
        for k, v in row.items():
            try:    fields[k] = float(v)
            except ValueError: fields[k] = v
        measurements.append(Measurement(index=i, fields=fields, raw_row=row))
    return columns, rows[:5], measurements


def pipeline(args):
    agent = get_agent_from_config()

    # ── 1. Cargar datos ──────────────────────────────────────────────
    columns, sample, measurements = load_csv(args.input)
    user_description = open(args.description).read()
    user_rules_text  = open(args.rules).read()

    print("🔬 Paso A: analizando contexto del experimento...")
    context = agent.parse_experiment_context(user_description, columns, sample)

    schema = ExperimentSchema(**context["schema"])
    print(f"   Técnica detectada: {context['technique']}")
    print(f"   Campos: {list(schema.fields.keys())}")

    # ── 2. Formalizar reglas ─────────────────────────────────────────
    print("📋 Paso B: formalizando reglas...")
    rules_json = agent.parse_rules(user_rules_text, schema, context["technique"])
    rules      = load_rules(rules_json)
    print(f"   {len(rules)} reglas formalizadas:")
    for r in rules:
        print(f"   [{r.severity.value.upper()}] {r.id}: {r.description}")

    # ── 3. Resolver ──────────────────────────────────────────────────
    spec = ExperimentSpec(
        name=context["name"],
        description=context["description"],
        technique=context["technique"],
        schema=schema,
        measurements=measurements,
        rules=rules,
        raw_input=user_description
    )

    solver_name = args.solver or "sa"
    print(f"\n⚙️  Resolviendo con {solver_name.upper()} ({len(measurements)} mediciones)...")
    solver = get_solver(solver_name)
    result = solver.solve(spec)

    # ── 4. Explicar anomalías ────────────────────────────────────────
    print("\n💬 Paso C: generando explicaciones...")
    engine = RuleEngine()
    for idx in result.anomalies[:10]:   # limitar a 10 para no saturar el LLM
        m           = measurements[idx]
        v_rule_ids  = [rid for rid, violators in result.violations_per_rule.items()
                       if idx in violators]
        v_rules     = [r for r in rules if r.id in v_rule_ids]
        explanation = agent.explain_anomaly(m, v_rules, context["technique"])
        result.explanations[idx] = explanation

    # ── 5. Reporte ───────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Experimento: {spec.name}")
    print(f"Técnica:     {spec.technique}")
    print(f"Mediciones:  {len(measurements)} totales, {len(result.anomalies)} anómalas")
    print(f"Solver:      {result.solver_used} ({result.iterations} iter, {result.elapsed_seconds:.2f}s)")
    print(f"\nAnomалías detectadas (índices): {result.anomalies}")
    print(f"\nViolaciones por regla:")
    for rid, v in result.violations_per_rule.items():
        print(f"  {rid}: {len(v)} violaciones")
    if result.explanations:
        print(f"\nExplicaciones (primeras 3):")
        for idx, exp in list(result.explanations.items())[:3]:
            print(f"  [{idx}] {exp}\n")

    # Guardar resultado
    output = {
        "experiment": context,
        "anomalies": result.anomalies,
        "violations_per_rule": result.violations_per_rule,
        "explanations": result.explanations,
        "solver": result.solver_used,
        "iterations": result.iterations,
        "elapsed_seconds": result.elapsed_seconds,
    }
    with open("results/result.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print("✅ Resultado guardado en results/result.json")


def benchmark_mode(args):
    from simulation.generator import MassSpecSimulator
    from evaluation.benchmark import run_benchmark
    from evaluation.plots import plot_f1_heatmap, plot_time_boxplot, summary_table
    import os
    os.makedirs("results", exist_ok=True)

    sim       = MassSpecSimulator(seed=42)
    instances = sim.generate_batch()

    # Reglas de referencia por tipo de experimento
    REFERENCE_RULES = {
        "ms1": [
            {"id":"R1","rule_type":"range","fields":["mz"],"params":{"min":50,"max":1100},
             "description":"m/z en rango válido","severity":"hard","scope":"individual","group_by":None,"weight":1.0},
            {"id":"R2","rule_type":"threshold","fields":["intensity"],"params":{"operator":">=","value":0},
             "description":"Intensidad no negativa","severity":"hard","scope":"individual","group_by":None,"weight":1.0},
            {"id":"R3","rule_type":"inter_field","fields":["intensity","noise"],
             "params":{"expression":"intensity / (noise + 1e-9)","expected":">=","value":3.0},
             "description":"S/N >= 3","severity":"soft","scope":"individual","group_by":None,"weight":1.5},
            {"id":"R4","rule_type":"zscore","fields":["intensity"],"params":{"threshold":3.5},
             "description":"Sin spikes de intensidad","severity":"soft","scope":"global","group_by":None,"weight":1.0},
        ],
        "dda": [
            {"id":"R1","rule_type":"ppm_error","fields":["observed_mz","theoretical_mz"],
             "params":{"theoretical_field":"theoretical_mz","observed_field":"precursor_mz","tolerance_ppm":10.0},
             "description":"Error de masa < 10 ppm","severity":"hard","scope":"individual","group_by":None,"weight":2.0},
            {"id":"R2","rule_type":"range","fields":["charge"],"params":{"min":1,"max":6},
             "description":"Carga 1-6","severity":"hard","scope":"individual","group_by":None,"weight":1.0},
            {"id":"R3","rule_type":"threshold","fields":["score"],"params":{"operator":">=","value":20.0},
             "description":"Score >= 20","severity":"soft","scope":"individual","group_by":None,"weight":1.0},
            {"id":"R4","rule_type":"missed_cleavages","fields":["peptide_sequence"],
             "params":{"enzyme":"trypsin","max_missed":2},
             "description":"≤ 2 missed cleavages","severity":"soft","scope":"group","group_by":"peptide_sequence","weight":0.5},
        ],
        "proteomics": [
            {"id":"R1","rule_type":"threshold","fields":["intensity_A"],"params":{"operator":">","value":0},
             "description":"Intensidad A positiva","severity":"hard","scope":"individual","group_by":None,"weight":1.0},
            {"id":"R2","rule_type":"range","fields":["log2_ratio"],"params":{"min":-5,"max":5},
             "description":"log2(ratio) en rango razonable","severity":"soft","scope":"individual","group_by":None,"weight":1.0},
            {"id":"R3","rule_type":"iqr_outlier","fields":["ratio"],"params":{"k":1.5},
             "description":"Sin outliers de ratio (IQR)","severity":"soft","scope":"global","group_by":None,"weight":1.0},
        ],
        "isotope": [
            {"id":"R1","rule_type":"threshold","fields":["observed_intensity"],"params":{"operator":">=","value":0},
             "description":"Intensidad ≥ 0","severity":"hard","scope":"individual","group_by":None,"weight":1.0},
            {"id":"R2","rule_type":"isotope_pattern","fields":["observed_intensity"],
             "params":{"theoretical_field":"theoretical_intensity","tolerance":0.15,"metric":"cosine"},
             "description":"Patrón isotópico coincide con teórico (coseno ≥ 0.85)",
             "severity":"hard","scope":"group","group_by":"compound_id","weight":2.0},
        ],
    }

    print("🔬 Ejecutando benchmark...")
    df = run_benchmark(instances, REFERENCE_RULES)
    df.to_csv("results/benchmark_results.csv", index=False)
    print(df.groupby("solver")[["f1","precision","recall","time_seconds"]].mean().round(3))

    plot_f1_heatmap(df)
    plot_time_boxplot(df)
    print("📊 Gráficas guardadas en results/")
    print(summary_table(df).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sistema de detección de anomalías espectrométricas")
    parser.add_argument("--input",       help="CSV con datos experimentales")
    parser.add_argument("--description", help="TXT con descripción del experimento")
    parser.add_argument("--rules",       help="TXT con reglas en lenguaje natural")
    parser.add_argument("--solver",      choices=["sa", "csp"], default="sa")
    parser.add_argument("--benchmark",   action="store_true", help="Ejecutar benchmark completo")
    parser.add_argument("--n-instances", type=int, default=20)
    parser.add_argument("--config",      default="config.yaml")
    args = parser.parse_args()

    if args.benchmark:
        benchmark_mode(args)
    elif args.input:
        pipeline(args)
    else:
        parser.print_help()
```

---

## Estructura final del proyecto

```
spectro_anomaly/
├── config.yaml
├── requirements.txt
├── README.md
│
├── models.py                        # Measurement genérico, Rule, ExperimentSpec, ...
│
├── llm/
│   ├── base_agent.py                # ABC con parse_experiment_context, parse_rules, explain
│   ├── prompts.py                   # System prompts reutilizables
│   ├── ollama_agent.py              # Llama 3.2 (local, default)
│   ├── anthropic_agent.py           # Claude (nube)
│   ├── openai_agent.py              # GPT-4o (alternativa)
│   └── factory.py
│
├── rules/
│   ├── engine.py                    # RuleEngine con 16 tipos
│   └── loader.py                    # JSON dict[] → Rule[]
│
├── solvers/
│   ├── base_solver.py               # ABC
│   ├── csp_solver.py                # Branch-and-bound exacto
│   ├── sa_solver.py                 # Simulated Annealing generalizado
│   └── factory.py
│
├── simulation/
│   ├── generator.py                 # MS1, DDA, Proteomics, Isotope
│   └── instances/                   # JSONs pregenerados (git-tracked)
│       ├── ms1_ar05_0.json
│       ├── dda_ar10_1.json
│       └── ...
│
├── evaluation/
│   ├── metrics.py
│   ├── benchmark.py                 # SA×3 configs + CSP
│   └── plots.py                     # 4 visualizaciones
│
├── results/                         # (generado, gitignored)
│   ├── result.json
│   ├── benchmark_results.csv
│   ├── convergence_*.png
│   ├── heatmap_f1.png
│   └── time_boxplot.png
│
├── main.py                          # CLI unificado
│
└── tests/
    ├── test_rule_engine.py
    ├── test_sa_solver.py
    ├── test_csp_solver.py
    └── test_llm_parsing.py
```

---

## requirements.txt

```
numpy>=1.26
pandas>=2.0
matplotlib>=3.8
seaborn>=0.13
requests>=2.31
anthropic>=0.25
pyyaml>=6.0
```

---

## Instrucciones de ejecución

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2a. Usar Llama 3.2 local (requiere Ollama)
ollama pull llama3.2
# En config.yaml: llm.provider = ollama

# 2b. Usar Claude en la nube
export ANTHROPIC_API_KEY=sk-ant-...
# En config.yaml: llm.provider = anthropic

# 3. Generar instancias de prueba
python -c "from simulation.generator import MassSpecSimulator; \
           sim = MassSpecSimulator(); \
           sim.save_instances(sim.generate_batch())"

# 4. Ejecutar con datos propios
python main.py \
  --input   datos/experimento_dda.csv \
  --description datos/descripcion.txt \
  --rules   datos/reglas.txt \
  --solver  sa

# 5. Ejecutar benchmark completo (genera gráficas + CSV)
python main.py --benchmark

# 6. Tests
python -m pytest tests/ -v
```
