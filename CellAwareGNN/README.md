# CellAwareGNN

Partie 2 du rapport ([`../common/docs/rapport/`](../common/docs/rapport/)). Les chiffres ci-dessous en sont tirés.

**CellAwareGNN lui-même n'a jamais été exécuté** : son graphe scPrimeKG n'est pas distribué. La question posée ici est
la sienne — le contexte cellulaire aide-t-il ? — testée avec les vecteurs de ProtScape et, dans le graphe, sur TxGNN.

## Au niveau protéine (section 2.2, 15 maladies, régression à noyau)

Code : `prot2.py` (le tableau), `prot.py` et `ctx.py` (choix des contextes par maladie).

| Question | Écart d'AUPRC [IC 95 % sur les maladies] |
|---|---|
| ProtScape moyenné + séquence − séquence seule | +0,055 [+0,034 ; +0,080] |
| ProtScape moyenné + séquence − sa copie permutée | +0,091 [+0,070 ; +0,113] |
| Garder le décalage propre à chaque cellule, contre le centrer | +0,000 |
| Réseau d'attention sur les contextes − moyenne à noyau | −0,149 [−0,188 ; −0,114] |

## Dans le graphe (section 2.4, cinq graines)

Le code des bras est partagé avec la partie 1 et se trouve dans `../common/` (`runner/arms.py`, `injection/abmil.py`,
`slurm/run_arm.sbatch`, `paired.py`).

| Contraste | Écart d'AUPRC [IC 95 % sur les graines] | Lecture |
|---|---|---|
| D − C : attention sur les contextes, contre leur moyenne | −0,0027 [−0,0082 ; +0,0027] | non établi |
| D − E : les sacs, contre les mêmes sacs permutés | +0,0088 [+0,0004 ; +0,0172] | mince |
| C − B : la moyenne, contre sa copie permutée | +0,0050 [−0,0007 ; +0,0108] | non établi |

Rien n'établit que le gain de ProtScape vienne du contexte cellulaire. Notes de conception de l'attention : `docs/`.
Mise en place : [`../README.md`](../README.md).
