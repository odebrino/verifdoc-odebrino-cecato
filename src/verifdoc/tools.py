"""Limit documentation-agent tool calls to the versioned project scope."""
import importlib
import inspect
from collections import Counter

from .retrieval import terms
from .sandbox import executer_python


TOOL_ARGUMENTS = {
    "recherche": ("query", "Find API documentation for a short technical question."),
    "signature": ("symbol", "Inspect the signature of one fully qualified documented API symbol."),
    "lister_membres": ("module", "List documented members of an uncertainties module or class."),
    "executer_python": ("code", "Run a small self-contained Python example in the isolated local runtime."),
}


def schemas():
    return [{"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {argument: {"type": "string"}},
                       "required": [argument], "additionalProperties": False},
    }} for name, (argument, description) in TOOL_ARGUMENTS.items()]


class DocumentationTools:
    def __init__(self, corpus):
        self.by_id = {row["id"]: row for row in corpus}
        self.modules = {name.rsplit(".", 1)[0] for name in self.by_id}
        self.words = {name: Counter(terms(name + " " + row["doc"])) for name, row in self.by_id.items()}

    def resolve(self, name):
        if name not in self.by_id and name not in self.modules:
            raise ValueError("Unsupported API symbol")
        path = name.split(".")
        for size in range(len(path), 0, -1):
            try:
                value = importlib.import_module(".".join(path[:size]))
            except ModuleNotFoundError:
                continue
            for field in path[size:]:
                value = getattr(value, field)
            return value
        raise ValueError("Unknown API symbol")

    def search(self, subject):
        query = set(terms(subject))
        candidates = sorted(self.words.items(), key=lambda pair: (
            -sum(min(3, pair[1][word]) for word in query), pair[0]))
        return [{"id": name + "#0", "signature": self.by_id[name].get("signature"),
                 "documentation": self.by_id[name]["doc"][:350]} for name, keywords in candidates[:4]
                if query.intersection(keywords)]

    def dispatch(self, name, arguments, *, source="assistant_tool_call"):
        if source != "assistant_tool_call":
            return {"status": "blocked", "output": "Only structured assistant tool calls may dispatch"}
        if name not in TOOL_ARGUMENTS:
            return {"status": "blocked", "output": "Unknown documentation tool"}
        argument, _ = TOOL_ARGUMENTS[name]
        if (not isinstance(arguments, dict) or set(arguments) != {argument}
                or not isinstance(arguments[argument], str) or not arguments[argument].strip()):
            return {"status": "blocked", "output": "Invalid tool arguments"}
        subject = arguments[argument]
        if len(subject) > (16_384 if name == "executer_python" else 512):
            return {"status": "blocked", "output": "Tool argument exceeds its size limit"}
        try:
            if name == "recherche":
                output = self.search(subject)
            elif name == "signature":
                output = str(inspect.signature(self.resolve(subject)))
            elif name == "lister_membres":
                members = set(dir(self.resolve(subject)))
                output = sorted(key for key in members if subject + "." + key in self.by_id)
            else:
                return executer_python(subject)
        except (ValueError, AttributeError, ImportError, TypeError, RuntimeError) as error:
            return {"status": "error", "output": str(error)}
        return {"status": "ok", "output": output}
