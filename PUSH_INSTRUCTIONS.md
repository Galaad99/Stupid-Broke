# Push vers GitHub

Le dépôt Git est initialisé et le premier commit est fait.

## 1. Ajouter ton dépôt distant

Remplace `TON_USERNAME` et `TON_REPO` par les tiens (ex. : `gregoiretachot` et `newsflow-analyst`) :

```bash
cd "/Users/gregoiretachot/Desktop/Stupid & Broke/newsflow-analyst"
git remote add origin https://github.com/TON_USERNAME/TON_REPO.git
```

Ou si tu utilises SSH :

```bash
git remote add origin git@github.com:TON_USERNAME/TON_REPO.git
```

## 2. Pousser le code

```bash
git push -u origin main
```

---

**Note :** Si GitHub refuse à cause de fichiers trop volumineux (> 100 Mo), enlève les PDF du suivi puis refais un commit :

```bash
git rm --cached "data/pdfs/processed/"*.pdf
git commit -m "Stop tracking PDFs (too large for GitHub)"
git push -u origin main
```

Tu peux ensuite ajouter `data/pdfs/processed/*.pdf` dans `.gitignore` pour ne plus les versionner.
