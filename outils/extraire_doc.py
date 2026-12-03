"""Extrait la documentation d'une bibliothèque Python installée (projet VérifDoc).

Usage :
    python outils/extraire_doc.py pint data/corpus/pint.jsonl
    python outils/extraire_doc.py pint data/corpus/pint.jsonl --max-modules 200

Produit un fichier JSONL, une ligne par symbole public documenté :
    {"id": "pint.Quantity.to", "type": "methode", "module": "pint",
     "signature": "(self, other=None, *contexts, **ctx_kwargs)", "doc": "...",
     "version": "0.24.4"}

C'est un POINT DE DÉPART : le découpage, le nettoyage et l'ajout d'autres
sources (README, tutoriels sous licence compatible) sont à votre charge.
Bibliothèque standard seulement.
"""
import argparse
import importlib
import inspect
import json
import pkgutil
import sys
import warnings


def version_de(nom):
    try:
        from importlib.metadata import version
        return version(nom)
    except Exception:
        mod = sys.modules.get(nom)
        return getattr(mod, "__version__", "inconnue")


def est_public(nom):
    return not nom.startswith("_")


def type_de(obj, parent_est_classe):
    if inspect.isclass(obj):
        return "classe"
    if inspect.ismodule(obj):
        return "module"
    if parent_est_classe and (inspect.isfunction(obj) or inspect.ismethoddescriptor(obj)):
        return "methode"
    if isinstance(obj, property):
        return "propriete"
    if callable(obj):
        return "fonction"
    return None


def signature_de(obj):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return ""


def modules_de(racine, max_modules):
    pkg = importlib.import_module(racine)
    noms = [racine]
    if hasattr(pkg, "__path__"):
        for info in pkgutil.walk_packages(pkg.__path__, prefix=racine + "."):
            parties = info.name.split(".")
            if any(p.startswith("_") for p in parties[1:]) or "test" in info.name:
                continue
            noms.append(info.name)
            if len(noms) >= max_modules:
                break
    return noms


def extraire(racine, max_modules=150):
    vus, lignes = set(), []
    version = version_de(racine.split(".")[0])
    for nom_mod in modules_de(racine, max_modules):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                mod = importlib.import_module(nom_mod)
            except Exception as e:  # dépendance optionnelle absente, etc.
                print(f"[ignoré] {nom_mod} : {type(e).__name__}", file=sys.stderr)
                continue
        doc_mod = inspect.getdoc(mod)
        if doc_mod and nom_mod not in vus:
            vus.add(nom_mod)
            lignes.append({"id": nom_mod, "type": "module", "module": nom_mod,
                           "signature": "", "doc": doc_mod, "version": version})
        for nom, obj in vars(mod).items():
            if not est_public(nom):
                continue
            # on ne garde que ce qui est défini dans la bibliothèque elle-même
            origine = getattr(obj, "__module__", "") or ""
            if not origine.startswith(racine):
                continue
            t = type_de(obj, False)
            if t not in ("classe", "fonction"):
                continue
            ident = f"{nom_mod}.{nom}"
            cle = (origine, getattr(obj, "__qualname__", nom))
            if cle in vus:
                continue
            vus.add(cle)
            doc = inspect.getdoc(obj) or ""
            if doc:
                lignes.append({"id": ident, "type": t, "module": nom_mod,
                               "signature": signature_de(obj), "doc": doc, "version": version})
            if t == "classe":
                for nom_m, membre in vars(obj).items():
                    if not est_public(nom_m):
                        continue
                    tm = type_de(membre, True)
                    if tm is None:
                        continue
                    doc_m = inspect.getdoc(membre) or ""
                    if not doc_m:
                        continue
                    cible = membre.fget if isinstance(membre, property) else membre
                    q = getattr(cible, "__qualname__", None)
                    cle_m = (getattr(cible, "__module__", ""), q) if q else (ident, nom_m)
                    if cle_m in vus:
                        continue
                    vus.add(cle_m)
                    lignes.append({"id": f"{ident}.{nom_m}", "type": tm, "module": nom_mod,
                                   "signature": signature_de(cible) if tm != "propriete" else "",
                                   "doc": doc_m, "version": version})
    return lignes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bibliotheque")
    ap.add_argument("sortie")
    ap.add_argument("--max-modules", type=int, default=150)
    a = ap.parse_args()
    lignes = extraire(a.bibliotheque, a.max_modules)
    with open(a.sortie, "w", encoding="utf-8") as f:
        for l in lignes:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    nb_mots = sum(len(l["doc"].split()) for l in lignes)
    print(f"{len(lignes)} symboles documentés, {nb_mots} mots de documentation -> {a.sortie}")


if __name__ == "__main__":
    main()
