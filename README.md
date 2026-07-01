# Currents Music Similarity

Analyse de similarité entre les morceaux de l'album *Currents* (Tame Impala) à partir
des représentations acoustiques apprises par **wav2vec 2.0**, sans aucune annotation.

Le principe : chaque morceau est découpé en trames de 20 ms, encodé par wav2vec 2.0 en
vecteurs de 768 dimensions, puis résumé par une distribution de **pseudo-tokens** obtenus
par clustering k-means. On compare enfin les morceaux entre eux dans cet espace d'unités
acoustiques auto-découvertes.

## Résultat

![Heatmap de similarité entre morceaux](heatmap_similarite.png)

Chaque case `(i, j)` donne la similarité cosinus entre les profils de pseudo-tokens des
morceaux *i* et *j*. Les zones claires signalent des morceaux acoustiquement proches ; les
interludes (*Gossip*, *Nangs*) se détachent nettement du reste de l'album.

## Démarche

```
audio brut  →  wav2vec 2.0 (last_hidden_state)  →  vecteurs 768-D par trame
            →  k-means (K = 50)                 →  pseudo-tokens
            →  profil par morceau               →  similarité cosinus  →  heatmap
```

1. **Extraction** — `Wav2Vec2Model` (`facebook/wav2vec2-base`, backbone sans tête) produit
   le `last_hidden_state` de chaque trame. Aucune transcription n'est utilisée : on exploite
   directement les représentations continues.
2. **Discrétisation** — un k-means (K = 50) sur l'ensemble des trames de l'album construit
   un « alphabet » de 50 unités acoustiques. Chaque trame reçoit l'ID de son cluster.
3. **Comparaison** — chaque morceau devient un histogramme normalisé sur les 50 tokens ;
   la similarité cosinus entre histogrammes donne la matrice 13×13 visualisée ci-dessus.

## Contenu du dépôt

| Fichier | Description |
|---|---|
| `B-SIDE_Stage.ipynb` | Notebook complet : config, extraction, k-means, heatmap |
| `heatmap_similarite.png` | Matrice de similarité entre les 13 morceaux |

## Utilisation

L'audio de *Currents* n'est **pas** inclus dans ce dépôt (contenu sous copyright).
Pour reproduire l'analyse, fournissez vos propres fichiers.

1. Placez les morceaux au format `.wav` dans un dossier, par exemple `CurrentsWav/`.
2. Adaptez le chemin `dossier = Path("...")` dans le notebook.
3. Exécutez les cellules dans l'ordre.

### Dépendances

```bash
pip install torch torchaudio transformers scikit-learn matplotlib soundfile
```

Le notebook détecte automatiquement le backend de calcul (MPS sur Apple Silicon, sinon CPU).

## Détails techniques

- **Modèle** : `facebook/wav2vec2-base` (~94 M paramètres, hidden size 768).
- **Fréquence d'échantillonnage** : 16 kHz mono (attendue par wav2vec 2.0).
- **Résolution temporelle** : ~50 trames/seconde (facteur de sous-échantillonnage 320).
- **Album analysé** : 13 morceaux, ~51 min, soit 154 230 trames au total.

## Contexte

Projet exploratoire réalisé dans le cadre d'un stage à l'ERTIM / INALCO, autour des
**pseudo-tokens acoustiques** et des représentations auto-supervisées pour la parole et
l'audio. *Currents* sert ici de terrain d'expérimentation pour observer ce qu'un modèle
auto-supervisé regroupe spontanément.

## Licence

Code sous licence MIT. L'audio de Tame Impala n'est pas distribué et reste la propriété
de ses ayants droit.
