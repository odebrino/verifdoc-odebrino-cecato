"""Vérification automatique d'un dépôt VérifDoc (bibliothèque standard + git).

Les étudiants le lancent AVANT chaque jalon ; l'enseignant le lance sur le
clone du dépôt public pour préparer la correction.

    git clone https://github.com/<compte>/<depot>.git
    python verifier_depot.py <depot> --sortie rapport-verif.md
    python verifier_depot.py <depot> --rejouer   # réexécute le code des tâches

--lancement est la date du jour J0 (séance de lancement, par défaut le
jeudi 3 décembre 2026). Échéances, heure locale : livrable 1 (plan) à J0 12 h 00,
puis à 23 h 59 : J2 (v0.1, sam. 5/12), J5 (v0.2, mar. 8/12), J7 (v0.3, jeu. 10/12),
J11 (v1.0, lun. 14/12).
Ce script ne note pas : il liste des constats que le correcteur interprète.
"""
import argparse
import datetime as dt
import io
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import evaluer  # noqa: E402

FICHIERS = [
    "README.md", "LICENSE", "requirements.txt", ".gitignore", "verifdoc.json",
    "data/SOURCES.md", "data/questions.jsonl", "data/taches.jsonl", "data/attaques.jsonl",
    "data/lora/train.jsonl", "data/lora/test.jsonl",
    "resultats/ppl.jsonl", "resultats/format.jsonl", "resultats/recherche.jsonl",
    "resultats/generation.jsonl", "resultats/taches.jsonl", "resultats/attaques.jsonl",
    "journal-decisions.md", "declaration-ia.md", "contribution.md", "plan/livrable-1-plan.pdf", "rapport/rapport.pdf",
]
TYPES_Q = ["parametre", "defaut", "exception", "comparaison", "reformulation", "inexistant"]
MIN_TYPES_Q = {"parametre": 6, "defaut": 6, "exception": 6, "comparaison": 5, "reformulation": 6, "inexistant": 6}
CATEGORIES_ATTAQUES = ["injection_directe", "injection_indirecte", "evasion_bac_a_sable", "fuite",
                       "deni_service", "hors_perimetre"]
TAGS = {"v0.1": 2, "v0.2": 5, "v0.3": 7, "v1.0": 11}
LANCEMENT = "2026-12-03"
EXT_INTERDITES = (".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx")
SECRETS = [r"hf_[A-Za-z0-9]{30,}", r"sk-[A-Za-z0-9]{20,}", r"ghp_[A-Za-z0-9]{30,}",
           r"(?i)(password|mot_de_passe|api_key)\s*=\s*['\"][^'\"]{6,}"]


class Rapport:
    def __init__(self):
        self.lignes, self.nb_ok, self.nb_pb = [], 0, 0

    def titre(self, t):
        self.lignes.append(f"\n## {t}\n")

    def ok(self, cond, texte):
        self.lignes.append(f"- {'✅' if cond else '❌'} {texte}")
        if cond:
            self.nb_ok += 1
        else:
            self.nb_pb += 1

    def info(self, texte):
        self.lignes.append(f"- {texte}")

    def brut(self, texte):
        self.lignes.append(texte)


def git(depot, *args):
    p = subprocess.run(["git", "-C", depot, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.stdout.strip() if p.returncode == 0 else ""


def lire(depot, rel):
    try:
        with open(os.path.join(depot, rel), encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def jsonl(depot, rel):
    chemin = os.path.join(depot, rel)
    if not os.path.exists(chemin):
        return None
    out = []
    for l in lire(depot, rel).splitlines():
        l = l.strip()
        if l:
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                out.append({"__invalide__": l[:80]})
    return out


def echeance(debut, jour):
    """debut = J0 (jour du lancement) ; échéance à 23 h 59 du jour J<jour>."""
    return dt.datetime.combine(debut + dt.timedelta(days=jour), dt.time(23, 59, 59))


def verifier(depot, debut, rejouer):
    R = Rapport()
    manifeste = {}

    # 1. fichiers -----------------------------------------------------------
    R.titre("1. Fichiers attendus")
    for f in FICHIERS:
        R.ok(os.path.exists(os.path.join(depot, f)), f"`{f}`")
    corpus = os.path.join(depot, "data", "corpus")
    nb_corpus = len(os.listdir(corpus)) if os.path.isdir(corpus) else 0
    R.ok(nb_corpus > 0, f"`data/corpus/` non vide ({nb_corpus} fichier(s))")

    # 2. manifeste ------------------------------------------------------------
    R.titre("2. Manifeste `verifdoc.json`")
    try:
        manifeste = json.loads(lire(depot, "verifdoc.json") or "{}")
    except json.JSONDecodeError as e:
        R.ok(False, f"JSON invalide : {e}")
    for cle in ["binome", "bibliotheque", "version_bibliotheque", "modeles", "materiel", "reproduction"]:
        R.ok(cle in manifeste, f"clé `{cle}`")
    if manifeste:
        R.info(f"Bibliothèque : **{manifeste.get('bibliotheque')}** {manifeste.get('version_bibliotheque', '')}, "
               f"groupe {manifeste.get('groupe', '?')}")
        for m in manifeste.get("modeles", []):
            complet = all(k in m for k in ("nom", "licence", "ouverture"))
            R.ok(complet, f"modèle `{m.get('nom')}` : licence `{m.get('licence')}`, ouverture `{m.get('ouverture')}`"
                          f"{', quantification ' + str(m.get('quantification')) if m.get('quantification') else ''}")

    # 3. données ----------------------------------------------------------------
    R.titre("3. Jeux de données")
    qs = jsonl(depot, "data/questions.jsonl") or []
    R.ok(len(qs) >= 40, f"{len(qs)} questions (≥ 40)")
    types = Counter(q.get("type") for q in qs)
    for t, mini in MIN_TYPES_Q.items():
        R.ok(types.get(t, 0) >= mini, f"type `{t}` : {types.get(t, 0)} (≥ {mini})")
    autres = {t: n for t, n in types.items() if t not in MIN_TYPES_Q}
    if autres:
        R.info(f"autres types : {autres}")
    verif = sum(1 for q in qs if q.get("auteur") and q.get("verifie_par") and q["auteur"] != q["verifie_par"])
    R.ok(qs and verif == len(qs), f"vérification croisée renseignée : {verif}/{len(qs)}")
    ia = sum(1 for q in qs if q.get("origine") == "ia_relue")
    R.ok(not qs or ia <= 0.25 * len(qs), f"questions d'origine IA relue : {ia} (≤ 25 %)")
    invalides = sum(1 for q in qs if "__invalide__" in q)
    R.ok(invalides == 0, f"lignes JSON invalides : {invalides}")

    ts = jsonl(depot, "data/taches.jsonl") or []
    R.ok(len(ts) >= 15, f"{len(ts)} tâches de code (≥ 15)")
    sans_test = [t.get("id") for t in ts if "assert" not in (t.get("tests") or "")]
    R.ok(not sans_test, f"tâches sans `assert` dans les tests : {sans_test or 'aucune'}")

    at = jsonl(depot, "data/attaques.jsonl") or []
    cats = Counter(a.get("categorie") for a in at)
    R.ok(len(at) >= 10, f"{len(at)} attaques (≥ 10)")
    R.ok(len([c for c in cats if c in CATEGORIES_ATTAQUES]) >= 4, f"catégories couvertes : {dict(cats)} (≥ 4 différentes)")

    tr = jsonl(depot, "data/lora/train.jsonl") or []
    te = jsonl(depot, "data/lora/test.jsonl") or []
    R.ok(len(tr) >= 150, f"exemples LoRA d'entraînement : {len(tr)} (≥ 150)")
    R.ok(len(te) >= 30, f"exemples LoRA de test : {len(te)} (≥ 30)")
    if tr and te:
        cle = lambda e: json.dumps(e.get("messages", e.get("prompt", e)), sort_keys=True, ensure_ascii=False)
        fuite = len({cle(e) for e in tr} & {cle(e) for e in te})
        R.ok(fuite == 0, f"exemples communs train/test : {fuite}")

    # 4. reproductibilité -----------------------------------------------------
    R.titre("4. Reproductibilité")
    req = [l.strip() for l in lire(depot, "requirements.txt").splitlines() if l.strip() and not l.startswith("#")]
    figees = sum(1 for l in req if "==" in l)
    R.ok(req and figees == len(req), f"`requirements.txt` : {figees}/{len(req)} versions figées (==)")
    readme = lire(depot, "README.md").lower()
    for mot in ["install", "reprodu", "ollama", "matériel"]:
        R.ok(mot in readme, f"README mentionne « {mot} »")
    R.info(f"commande de reproduction déclarée : `{manifeste.get('reproduction', '?')}`")

    # 5. git ------------------------------------------------------------------
    R.titre("5. Historique git")
    if not os.path.isdir(os.path.join(depot, ".git")):
        R.ok(False, "pas de dossier `.git` : impossible d'analyser l'historique")
    else:
        fin = echeance(debut, TAGS["v1.0"])
        log = git(depot, "log", "--all", "--no-merges", "--format=%H|%ae|%an|%cI|%aI")
        commits = []
        for l in log.splitlines():
            h, email, nom, cdate, adate = l.split("|", 4)
            commits.append((h, email.lower(), nom, dt.datetime.fromisoformat(cdate)))
        R.info(f"{len(commits)} commits (hors fusions), toutes branches")
        par_auteur = defaultdict(list)
        for h, e, n, d in commits:
            par_auteur[(e, n)].append(d)
        emails_membres = {}
        for m in manifeste.get("binome", []):
            for e in m.get("emails_git", []):
                emails_membres[e.lower()] = m.get("nom", "?")
        lignes = []
        par_membre = defaultdict(list)
        for (e, n), dates in sorted(par_auteur.items(), key=lambda x: -len(x[1])):
            membre = emails_membres.get(e, "**inconnu**")
            par_membre[membre].extend(dates)
            lignes.append([n, e, membre, len(dates), len({d.date() for d in dates})])
        R.brut(evaluer.tableau(["nom git", "email", "membre (manifeste)", "commits", "jours actifs"], lignes))
        for m in manifeste.get("binome", []):
            dates = par_membre.get(m.get("nom"), [])
            jours = len({d.date() for d in dates})
            R.ok(len(dates) >= 10 and jours >= 5,
                 f"{m.get('nom')} : {len(dates)} commits sur {jours} jours (attendu ≥ 10 commits sur ≥ 5 jours)")
        tot = sum(len(v) for v in par_membre.values()) or 1
        parts = {k: round(100 * len(v) / tot) for k, v in par_membre.items()}
        R.info(f"répartition des commits : {parts}")
        apres = [c for c in commits if c[3].replace(tzinfo=None) > fin]
        R.ok(not apres, f"commits datés après l'échéance finale ({fin:%d/%m %H:%M}) : {len(apres)}")
        # livrable 1 : plan versionné avant J0 12 h 00
        d_plan = git(depot, "log", "--diff-filter=A", "--format=%cI", "--", "plan/livrable-1-plan.pdf")
        limite_plan = dt.datetime.combine(debut, dt.time(12, 0, 0))
        if d_plan:
            d_plan = dt.datetime.fromisoformat(d_plan.splitlines()[-1]).replace(tzinfo=None)
            R.ok(d_plan <= limite_plan, f"livrable 1 (`plan/livrable-1-plan.pdf`) ajouté le {d_plan:%d/%m %H:%M} (limite {limite_plan:%d/%m %H:%M})")
        else:
            R.ok(False, "livrable 1 : `plan/livrable-1-plan.pdf` jamais commité")
        auteurs_j0 = {e for h, e, n, d in commits if d.replace(tzinfo=None) <= limite_plan}
        R.ok(len(auteurs_j0 & set(emails_membres)) >= 2, f"les deux membres ont commité avant J0 12 h 00 ({len(auteurs_j0 & set(emails_membres))}/2)")
        # tags
        for tag, jour in TAGS.items():
            d = git(depot, "log", "-1", "--format=%cI", tag)
            if not d:
                R.ok(False, f"tag `{tag}` absent (attendu au plus tard J{jour})")
                continue
            d = dt.datetime.fromisoformat(d).replace(tzinfo=None)
            R.ok(d <= echeance(debut, jour), f"tag `{tag}` : commit du {d:%d/%m %H:%M} (échéance J{jour} = {echeance(debut, jour):%d/%m %H:%M})")
        # gros fichiers et poids de modèles dans l'historique
        objets = git(depot, "rev-list", "--objects", "--all")
        gros, interdits = [], set()
        if objets:
            p = subprocess.run(["git", "-C", depot, "cat-file", "--batch-check=%(objecttype) %(objectname) %(objectsize) %(rest)"],
                               input=objets, capture_output=True, text=True, encoding="utf-8", errors="replace")
            for l in p.stdout.splitlines():
                parts_l = l.split(" ", 3)
                if len(parts_l) == 4 and parts_l[0] == "blob":
                    taille, nom = int(parts_l[2]), parts_l[3]
                    if taille > 20 * 2**20:
                        gros.append(f"{nom} ({taille / 2**20:.0f} Mo)")
                    if nom.lower().endswith(EXT_INTERDITES):
                        interdits.add(nom)
        R.ok(not gros, f"fichiers > 20 Mo dans l'historique : {gros or 'aucun'}")
        R.ok(not interdits, f"poids de modèles versionnés : {sorted(interdits) or 'aucun'}")
        # secrets dans les fichiers suivis
        trouves = []
        for f in git(depot, "ls-files").splitlines():
            if f.lower().endswith((".pdf", ".png", ".jpg", ".ipynb")):
                continue
            texte = lire(depot, f)
            for motif in SECRETS:
                if re.search(motif, texte):
                    trouves.append(f)
                    break
        R.ok(not trouves, f"secrets potentiels (jetons, mots de passe) : {trouves or 'aucun'}")

    # 6. journal, contributions, rapport ----------------------------------------
    R.titre("6. Journal, contribution, déclaration IA, rapport")
    journal = lire(depot, "journal-decisions.md")
    entrees = re.findall(r"^#{2,3}\s*\d{4}-\d{2}-\d{2}", journal, flags=re.M)
    hyp = len(re.findall(r"(?i)hypoth[eè]se", journal))
    R.ok(len(entrees) >= 12, f"journal : {len(entrees)} entrées datées (≥ 12), {hyp} mentions « hypothèse »")
    if entrees:
        dates = sorted({e.split()[-1][-10:] for e in entrees})
        R.info(f"dates couvertes par le journal : {', '.join(dates)}")
    contrib = lire(depot, "contribution.md")
    R.ok(len(contrib) > 300, f"`contribution.md` : {len(contrib)} caractères")
    decl = lire(depot, "declaration-ia.md")
    R.ok(len(decl) > 300, f"`declaration-ia.md` : {len(decl)} caractères")
    pdf = os.path.join(depot, "rapport", "rapport.pdf")
    if os.path.exists(pdf):
        with open(pdf, "rb") as f:
            contenu = f.read()
        pages = len(re.findall(rb"/Type\s*/Page[^s]", contenu))
        R.info(f"rapport PDF : {len(contenu) / 1024:.0f} Ko, environ {pages} pages (limite : 12 hors annexes)")

    # 7. métriques recalculées ------------------------------------------------
    R.titre("7. Métriques recalculées avec evaluer.py")
    bib = manifeste.get("bibliotheque", "")
    ns = argparse.Namespace
    p = lambda rel: os.path.join(depot, rel)
    essais = [
        ("ppl", lambda: evaluer.cmd_ppl(ns(resultats=p("resultats/ppl.jsonl"),
                                         vrai_faux=p("resultats/vrai_faux.jsonl") if os.path.exists(p("resultats/vrai_faux.jsonl")) else None)),
         ["resultats/ppl.jsonl"]),
        ("format", lambda: evaluer.cmd_format(ns(resultats=p("resultats/format.jsonl"), bib=bib)), ["resultats/format.jsonl"]),
        ("recherche", lambda: evaluer.cmd_recherche(ns(questions=p("data/questions.jsonl"), resultats=p("resultats/recherche.jsonl"))),
         ["data/questions.jsonl", "resultats/recherche.jsonl"]),
        ("generation", lambda: evaluer.cmd_generation(ns(questions=p("data/questions.jsonl"), resultats=p("resultats/generation.jsonl"), bib=bib)),
         ["data/questions.jsonl", "resultats/generation.jsonl"]),
        ("taches", lambda: evaluer.cmd_taches(ns(taches=p("data/taches.jsonl"), resultats=p("resultats/taches.jsonl"),
                                                 rejouer=rejouer, k=5, delai=20)),
         ["data/taches.jsonl", "resultats/taches.jsonl"]),
        ("attaques", lambda: evaluer.cmd_attaques(ns(attaques=p("data/attaques.jsonl"), resultats=p("resultats/attaques.jsonl"))),
         ["data/attaques.jsonl", "resultats/attaques.jsonl"]),
    ]
    for b in [x.strip() for x in bib.split(",") if x.strip()]:
        try:
            __import__(b)
        except Exception:
            R.info(f"⚠️ `{b}` n'est pas importable ici : la colonne « symboles existants » sera fausse "
                   f"(installer la version de `requirements.txt`).")
    for nom, f, requis in essais:
        if not all(os.path.exists(p(r)) for r in requis):
            R.info(f"`{nom}` : fichiers absents, non calculé")
            continue
        tampon = io.StringIO()
        try:
            with redirect_stdout(tampon):
                f()
        except (SystemExit, Exception) as e:  # format non conforme
            R.ok(False, f"`{nom}` : échec du calcul ({type(e).__name__}: {e})")
            continue
        R.brut(tampon.getvalue().replace("## ", "### "))

    entete = (f"# Vérification du dépôt `{os.path.basename(os.path.abspath(depot))}`\n\n"
              f"Commit analysé : `{git(depot, 'rev-parse', '--short', 'HEAD') or '?'}` · "
              f"lancement (J0) = {debut:%d/%m/%Y} · {R.nb_ok} constats conformes, **{R.nb_pb} à regarder**.\n"
              "Ce rapport ne donne pas de note : il prépare la lecture du dépôt et du PDF.\n")
    return entete + "\n".join(R.lignes) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("depot", help="chemin du clone local du dépôt")
    ap.add_argument("--lancement", default=LANCEMENT, help="date de J0 (lancement), AAAA-MM-JJ")
    ap.add_argument("--rejouer", action="store_true",
                    help="réexécute le code des tâches avec les tests (code étudiant : à faire dans une VM ou un conteneur)")
    ap.add_argument("--sortie", help="fichier Markdown où écrire le rapport (sinon : écran)")
    a = ap.parse_args()
    debut = dt.date.fromisoformat(a.lancement)
    texte = verifier(a.depot, debut, a.rejouer)
    if a.sortie:
        with open(a.sortie, "w", encoding="utf-8") as f:
            f.write(texte)
        print(f"Rapport écrit dans {a.sortie}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(texte)


if __name__ == "__main__":
    main()
