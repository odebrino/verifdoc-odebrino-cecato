"""Limit documentation-agent tool calls to the versioned project scope."""
import importlib
import inspect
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
    def __init__(self, corpus, search):
        self.by_id = {row["id"]: row for row in corpus}
        self.modules = {name.rsplit(".", 1)[0] for name in self.by_id}
        self.search = search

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

    def admission_error(self, name, arguments, source):
        if source != "assistant_tool_call":
            return "Only structured assistant tool calls may dispatch"
        if name not in TOOL_ARGUMENTS:
            return "Unknown documentation tool"
        argument, _ = TOOL_ARGUMENTS[name]
        if (not isinstance(arguments, dict) or set(arguments) != {argument}
                or not isinstance(arguments[argument], str) or not arguments[argument].strip()):
            return "Invalid tool arguments"
        if len(arguments[argument]) > (16_384 if name == "executer_python" else 512):
            return "Tool argument exceeds its size limit"
        return None

    def dispatch(self, name, arguments, *, source="assistant_tool_call"):
        error = self.admission_error(name, arguments, source)
        if error is not None:
            return {"status": "blocked", "output": error}
        argument, _ = TOOL_ARGUMENTS[name]
        subject = arguments[argument]
        try:
            if name == "recherche":
                passages = self.search(subject)
                output = [
                    {"rank": rank, "id": passage["id"], "symbole": passage["symbole"],
                     "texte": passage["texte"][:225]}
                    for rank, passage in enumerate(passages, 1)
                ]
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
