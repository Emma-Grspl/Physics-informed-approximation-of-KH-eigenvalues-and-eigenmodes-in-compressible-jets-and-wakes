# Passation scientifique — Harmonisation des études Kelvin–Helmholtz en couche de mélange et en jet-sillage

## 1. Contexte et objectif de cette conversation

Je prépare actuellement un article scientifique, destiné au Journal of Computational Physics, consacré à la résolution de problèmes de stabilité linéaire de Kelvin–Helmholtz (KH) compressibles par Physics-Informed Neural Networks (PINNs).

Le premier projet concerne une couche de mélange compressible, étudiée dans les régimes subsonique et supersonique. Les campagnes principales d'entraînement sont terminées. Les atlas neuronaux sont figés, les résultats ont été audités et plusieurs expériences complémentaires sont actuellement réalisées afin de renforcer la rigueur scientifique de l'article.

En parallèle, j'ai développé une autre étude concernant l'instabilité de Kelvin–Helmholtz dans une configuration jet-sillage, correspondant au projet Part III.

L'objectif de cette conversation est de réaliser un audit scientifique approfondi du projet jet-sillage et de déterminer si sa méthodologie est cohérente avec celle de l'article sur les couches de mélange.

Je ne souhaite pas nécessairement reproduire exactement les architectures, les hyperparamètres ou les budgets numériques. Les deux configurations physiques présentent des difficultés différentes. En revanche, je souhaite harmoniser :

- La formulation du problème spectral.
- La définition et la certification des références classiques.
- La sélection des branches spectrales.
- Les représentations neuronales des eigenpairs.
- La logique de préentraînement et d'optimisation conjointe.
- La comptabilisation du budget de supervision classique.
- La séparation TRAIN, développement, validation et TEST.
- La définition des métriques scientifiques.
- Les stratégies d'inférence et de shooting.
- Les baselines classiques.
- L'analyse des échecs.
- Les benchmarks computationnels.
- La reproductibilité et la traçabilité des résultats.

Tu dois utiliser la méthodologie détaillée ci-dessous comme référence pour auditer le projet jet-sillage.

Ne suppose pas qu'une expérience a été réalisée simplement parce qu'elle serait scientifiquement pertinente. Vérifie les scripts, configurations, checkpoints, manifestes, résultats et historiques réellement disponibles.

---

# PARTIE I — ARTICLE KH EN COUCHE DE MÉLANGE

## 2. Formulation physique

Le problème concerne la stabilité linéaire temporelle d'une couche de mélange compressible, dans le cadre des équations d'Euler non visqueuses, autour du profil de vitesse adimensionné :

\[
U(y)=\tanh(y).
\]

La densité et la pression de l'écoulement de base sont uniformes.

Les perturbations sont recherchées sous forme de modes normaux :

\[
\widetilde{\boldsymbol q}(x,y,t)
=
\operatorname{Re}
\left[
\widehat{\boldsymbol q}(y)
e^{i\alpha(x-ct)}
\right].
\]

Le nombre d'onde longitudinal \(\alpha>0\) est réel. La vitesse de phase complexe est :

\[
c=c_r+ic_i.
\]

La fréquence complexe et le taux de croissance temporel sont :

\[
\omega=\alpha c,
\qquad
\omega_i=\alpha c_i.
\]

Une instabilité temporelle correspond à \(c_i>0\).

Après élimination des autres perturbations, l'équation spectrale en pression est :

\[
p''-\frac{2U'}{U-c}p'
-\alpha^2\left[1-M^2(U-c)^2\right]p=0.
\]

Le problème spectral est non linéaire en \(c\), puisque la valeur propre intervient dans les coefficients de l'équation et les conditions aux limites.

Les autres champs physiques sont reconstruits à partir de la pression et de sa dérivée :

\[
\rho=M^2p,
\]

\[
v=-\frac{p'}{i\alpha(U-c)},
\]

\[
u=-\frac{U'v+i\alpha p}{i\alpha(U-c)}.
\]

Les modes étudiés décroissent exponentiellement dans les champs lointains.

Pour \(U_\pm=\pm1\), on définit :

\[
\lambda_\pm(c)
=
\alpha\sqrt{1-M^2(U_\pm-c)^2},
\]

avec sélection de la racine carrée telle que :

\[
\operatorname{Re}(\lambda_\pm)>0.
\]

Les conditions asymptotiques sont :

\[
p'(-L)-\lambda_-p(-L)=0,
\]

\[
p'(L)+\lambda_+p(L)=0.
\]

La variable de Riccati est :

\[
\gamma=\frac{p'}p.
\]

Elle satisfait :

\[
\gamma'
=
-\gamma^2
+\frac{2U'}{U-c}\gamma
+\alpha^2[1-M^2(U-c)^2].
\]

Les conditions de décroissance deviennent :

\[
\gamma(-L)=\lambda_-,
\qquad
\gamma(L)=-\lambda_+.
\]

Attention : les symétries, les limites asymptotiques de vitesse, les conditions centrales et les relations spectrales du jet-sillage devront être redérivées à partir de son propre profil. Il ne faut pas transférer automatiquement celles de la couche de mélange.

## 3. Distinction des régimes physiques

### 3.1. Régime subsonique

L'étude concerne la branche KH stationnaire :

\[
c_r=0,
\qquad
c=ic_i,
\qquad
c_i>0.
\]

La frontière analytique de neutralité est :

\[
M^2+\alpha^2=1.
\]

On introduit :

\[
\eta=\frac{\alpha}{\sqrt{1-M^2}}.
\]

Le domaine neuronal étudié est :

\[
(M,\eta)\in[0.02,0.98]^2.
\]

Le passage aux coordonnées physiques utilise :

\[
\alpha=\eta\sqrt{1-M^2}.
\]

Ce changement de coordonnées permet de mieux représenter la proximité de la frontière de stabilité et de couvrir le domaine instable par des rectangles.

La symétrie modale exploitée dans l'atlas subsonique est :

\[
p(-y)=p(y)^*,
\]

\[
p'(-y)=-p'(y)^*.
\]

La normalisation impose :

\[
p(0)=1,
\qquad
\operatorname{Re}(p'(0))=0.
\]

### 3.2. Régime supersonique

Le domaine considéré est :

\[
M\in[1,2].
\]

L'atlas couvre des régions dans :

\[
\alpha\in[0.04695,0.36].
\]

Le support TEST historique contient des nombres d'onde compris approximativement entre 0,05 et 0,35965.

Les deux composantes de la vitesse de phase doivent être prédites :

\[
c=c_r+ic_i.
\]

La symétrie spectrale

\[
c\mapsto-\overline c
\]

permet de sélectionner un représentant satisfaisant \(c_r\geq0\) pour les recherches classiques.

Plusieurs valeurs propres instables peuvent exister pour une même coordonnée physique.

Nous ne prétendons pas identifier toutes les branches spectrales, ni déterminer la frontière globale de stabilité supersonique. Les modèles apprennent des eigenpairs de référence sélectionnés et numériquement certifiés.

Aucune contrainte de parité modale n'est appliquée dans les PINNs supersoniques.

---

# PARTIE II — CONSTRUCTION ET CERTIFICATION DES RÉFÉRENCES CLASSIQUES

## 4. Principe général

La méthode neuronale ne remplace pas la nécessité de construire des références classiques fiables.

Chaque ancre complète correspond à une coordonnée paramétrique pour laquelle on dispose :

- De la valeur propre complexe appropriée.
- Du mode de pression complexe.
- De sa dérivée physique.
- Des champs de Riccati nécessaires selon la représentation choisie.
- Des informations de certification et de provenance.

Une ancre classique désigne une coordonnée physique distincte, et non le nombre de points spatiaux échantillonnés dans un profil modal.

La certification numérique d'une solution et son appartenance à la branche physique recherchée sont deux questions distinctes.

## 5. Références historiques subsoniques

Le solveur historique Mstab17 utilise la formulation de Riccati.

Ses paramètres documentés comprennent :

- Intégrateur RK45.
- Tolérances nominales \(rtol=10^{-10}\), \(atol=10^{-12}\).
- Demi-domaines compris entre 10 et 80.
- Raccordement de Riccati à \(y=1\).
- Scan spectral sur 61 points.
- Minimisation scalaire bornée avec tolérance paramétrique \(10^{-4}\).
- Ajustement de l'amplitude logarithmique pour raccorder les profils de pression.
- Seuils historiques de mismatch spectral et modal de 0,05 et 0,01.

Une étude de convergence a été réalisée sur 2 012 coordonnées : les 2 000 coordonnées TEST et 12 références des expériences préliminaires.

Trois niveaux de raffinement ont été utilisés :

| Niveau | rtol | atol |
|---|---:|---:|
| R0 | \(10^{-10}\) | \(10^{-12}\) |
| R1 | \(10^{-11}\) | \(10^{-13}\) |
| R2 | \(10^{-12}\) | \(10^{-14}\) |

Résultats maximaux :

| Comparaison | Écart absolu en \(c_i\) | Écart relatif en pression |
|---|---:|---:|
| R0–R1 | \(9.22\times10^{-10}\) | \(3.60\times10^{-9}\) |
| R1–R2 | \(6.28\times10^{-11}\) | \(4.38\times10^{-10}\) |

Une comparaison externe a également été réalisée avec 351 points digitizés des courbes de taux de croissance temporel de Blumen.

Les contours positifs sont reconstruits à partir d'une grille classique 15 × 15, et la frontière neutre est analytique.

La distance euclidienne moyenne entre les points digitizés et les contours obtenus est \(3.16\times10^{-3}\) dans le plan \((M,\alpha)\).

L'incertitude de digitisation n'a pas été quantifiée indépendamment.

Attention : une très bonne convergence vis-à-vis des tolérances d'intégration ne garantit pas que la minimisation spectrale historique trouve une racine exacte. Cette distinction motive actuellement une expérience complémentaire.

## 6. Références historiques supersoniques

Le référentiel final contient 2 000 eigenpairs.

La certification spectrale repose sur :

- Un résidu complexe de raccordement inférieur ou égal à \(10^{-8}\).
- Trois résolutions spectrales : \(L=50\), une version raffinée à \(L=50\), et \(L=60\).
- Un écart maximal inférieur à \(10^{-7}\) entre les composantes des valeurs propres obtenues.

La certification modale compare des reconstructions à différentes résolutions :

| Niveau | L | Pas spatial | Pas maximal | rtol | atol |
|---|---:|---:|---:|---:|---:|
| Coarse | 40 | 0.05 | 0.5 | \(10^{-9}\) | \(10^{-11}\) |
| Nominal | 40 | 0.025 | 0.25 | \(10^{-10}\) | \(10^{-12}\) |
| Strict | 50 | 0.0125 | 0.125 | \(10^{-11}\) | \(10^{-13}\) |

Les critères comprennent :

- Résidu de raccordement modal inférieur à \(10^{-6}\).
- Taux de décroissance asymptotique positifs.
- Amplitudes de pression aux frontières inférieures à \(10^{-5}\).
- Écart relatif en pression entre reconstructions nominale et stricte inférieur à \(10^{-3}\).

Les 2 000 références finales satisfont les contrôles requis.

Résultats :

- Écart spectral maximal entre raffinements : environ \(3.22\times10^{-9}\).
- Écart modal maximal nominal/strict : \(1.046\times10^{-5}\).
- Résidu modal strict maximal : \(8.109\times10^{-9}\).
- 1 987 références passent les trois résolutions modales.
- 13 passent les résolutions nominale et stricte après un échec au niveau coarse.

## 7. Multiplicité spectrale et sélection de branche

La présence de plusieurs racines est une difficulté majeure.

Par exemple, en supersonique, à :

\[
(M,\alpha)=(1.1,0.09),
\]

deux racines instables sont identifiées :

\[
c^{(1)}\simeq0.184991912i,
\]

\[
c^{(2)}\simeq0.109206938i.
\]

Les deux sont numériquement certifiées et leurs modes de pression présentent un overlap d'environ 0,99674.

Une continuation classique locale depuis les contours de Blumen soutient la sélection de la seconde racine.

Cette continuation comprend 35 eigenpairs. Le minimum des overlaps entre modes adjacents est 0,99983.

La continuation inverse donne un écart spectral maximal de \(2.25\times10^{-7}\), modulo la symétrie spectrale.

Quatre références historiques ont été corrigées à la suite de cette analyse, avant la reconstruction finale du référentiel.

Il faut retenir deux principes fondamentaux pour le jet-sillage :

1. La convergence d'un solveur vers une racine n'établit pas son appartenance à la branche recherchée.
2. Un excellent overlap modal ne suffit pas à identifier une branche spectrale.

---

# PARTIE III — EXPÉRIENCES NEURONALES PRÉLIMINAIRES

Les expériences historiques P1, P2 et P3 décrites dans cette partie désignent les étapes originales de construction de l'article, et non les campagnes complémentaires P1/P2 introduites en décembre 2026.

## 8. P1 historique — Apprentissage physics-only en un point

Cette première expérience concerne :

\[
M=0.5,\qquad \alpha=0.5.
\]

La référence classique est :

\[
c_i^{ref}=0.267325913.
\]

Deux réseaux distincts sont utilisés :

- Réseau spectral prédisant \(c_i\).
- Réseau modal prédisant la variable de Riccati complexe.

Architecture :

| Réseau | Couches cachées | Largeur |
|---|---:|---:|
| Spectral | 2 | 80 |
| Modal | 4 | 160 |

La sortie spectrale utilise une softplus afin d'imposer un taux de croissance positif.

La coordonnée spatiale est compactifiée selon :

\[
y=\frac{3\xi}{1-\xi^2+10^{-8}}.
\]

Entraînement :

- Adam.
- Learning rate initial : \(10^{-3}\).
- Gradient clipping : 1.
- 512 points de collocation intérieurs.
- 64 points par frontière.
- 20 000 epochs.
- Cinq seeds : 1234, 2345, 3456, 4567 et 5678.

La loss ne contient aucune supervision classique spectrale ou modale.

Cependant, des métriques classiques interviennent dans les audits et le dispositif historique de sélection des checkpoints. Il ne faut donc pas présenter cette expérience comme une procédure intégralement aveugle aux références.

Les checkpoints retenus sont les `model_best.pt`, et non les checkpoints terminaux.

Résultats moyens des cinq réalisations :

| Métrique | Erreur |
|---|---:|
| Erreur absolue en \(c_i\) | \(1.11\times10^{-2}\) |
| Erreur relative en pression | \(1.43\times10^{-2}\) |
| Erreur relative de Riccati | \(4.44\times10^{-2}\) |

Deux trajectoires d'entraînement atteignent transitoirement une erreur spectrale inférieure à \(10^{-4}\), mais cette précision n'est pas conservée de manière fiable.

Conclusion : les contraintes physiques seules peuvent conduire vers l'eigenpair recherché, mais elles ne garantissent pas une convergence spectrale suffisamment précise et reproductible avec ce protocole.

## 9. P2 historique — Apprentissage paramétrique physics-only et hybride

Le nombre de Mach est fixé :

\[
M=0.5.
\]

Le nombre d'onde varie sur :

\[
\alpha\in[0.1,0.8].
\]

L'architecture comprend :

- Un réseau spectral partagé sur tout l'intervalle.
- Deux réseaux modaux spécialisés, séparés à \(\alpha=0.4\).

Deux stratégies d'entraînement sont comparées à architecture et budget identiques :

1. Physics-only.
2. Physics-informed avec supervision classique sparse.

Le protocole hybride utilise exactement quatre eigenpairs classiques complets :

\[
\alpha\in\{0.1,0.287,0.52,0.8\}.
\]

Chaque eigenpair fournit une valeur propre et un mode de Riccati.

La loss hybride est :

\[
\mathcal L
=
\mathcal L_{\mathrm{physics}}
+5\mathcal L_{c_i}
+\mathcal L_\gamma.
\]

Les deux protocoles utilisent cinq seeds appariées et 20 000 epochs.

Onze nombres d'onde sont évalués pour chaque seed, soit 55 évaluations par méthode. Huit des onze nombres d'onde évalués ne sont pas des ancres supervisées.

Résultats :

| Erreur moyenne | Physics-only | Hybride |
|---|---:|---:|
| Erreur absolue en \(c_i\) | 0.02419 | 0.00293 |
| Erreur relative en pression | 0.02641 | 0.00510 |
| Erreur relative de Riccati | 0.09711 | 0.02226 |

Le protocole hybride améliore :

- L'erreur spectrale dans 50/55 comparaisons appariées.
- Les deux erreurs modales dans 55/55 comparaisons.

Ces résultats motivent l'introduction d'une supervision classique sparse, simultanément spectrale et modale, dans les atlas paramétriques.

Ils ne démontrent pas à eux seuls la contribution des résidus physiques par rapport à une architecture data-only, puisque cette dernière ablation n'a pas encore été réalisée dans le protocole final.

---

# PARTIE IV — ATLAS SUBSONIQUE

## 10. Construction de l'atlas

Le domaine \((M,\eta)\) est divisé en 50 charts rectangulaires non uniformes et recouvrants.

L'atlas canonique est :

`C50_N720_BASELINE_FULL_MODAL_RELEASE_v1`

Il contient :

- 50 experts.
- 720 ancres classiques distinctes et complètes.
- 864 affectations locales d'ancres.

Les 720 coordonnées sont issues de :

- 320 coordonnées Sobol globales.
- 8 coordonnées locales supplémentaires par chart, soit 400.

Les seeds de génération sont 20261020 pour les coordonnées globales et \(20261021+j\) pour le chart \(j\).

Une ancre peut être affectée à plusieurs charts si leurs domaines se recouvrent.

Il faut donc distinguer :

- 720 résolutions classiques distinctes.
- 864 occurrences locales de supervision.
- Le nombre de points spatiaux utilisés par chaque profil.
- Le nombre de collocations physiques sans labels.

La géométrie des charts et le budget de 720 ancres ont été retenus après des études exploratoires. Ils ne constituent pas un optimum démontré.

## 11. Architecture spectrale

Chaque chart contient un réseau spectral indépendant.

Les entrées sont les coordonnées localement normalisées et leurs combinaisons :

\[
(\hat\eta,\hat M,\hat\eta^2,\hat\eta\hat M,\hat M^2).
\]

Architecture :

- Trois couches cachées.
- Largeur 96.
- Activations tanh.

La sortie est :

\[
c_i=\operatorname{softplus}(r)+10^{-10}.
\]

Le biais spectral est initialisé par l'inverse de la softplus de la moyenne locale de \(c_i\), avec un plancher de \(10^{-5}\).

Les poids de la dernière couche sont initialement multipliés par 0,05.

## 12. Architecture modale

Contrairement aux expériences préliminaires, l'atlas subsonique prédit directement la pression complexe et une variable dérivée.

Les deux champs sont représentés par des sorties indépendantes du réseau.

Leur compatibilité est imposée dans la loss physique.

Trois formulations sont utilisées :

| Formulation | Nombre d'experts |
|---|---:|
| Pression et dérivée standard \((p,q)\) | 9 |
| Pression et dérivée avec features enrichies | 24 |
| Pression et dérivée mise à l'échelle \((p,Q)\) | 17 |

Avec :

\[
q=p_y,
\qquad
Q=\frac q\alpha.
\]

Les réseaux modaux utilisent :

- Activations SiLU.
- 7 ou 8 couches cachées.
- Largeurs 256, 320 ou 384.
- 12, 14 ou 16 harmoniques de Fourier.
- Coordonnées paramétriques localement normalisées.
- Coordonnée spatiale normalisée \(z=y/Y_k\).

La formulation enrichie ajoute notamment :

\[
\hat\eta,\quad
2\sqrt{1-M^2}-1,\quad
\tanh(\alpha y),\quad
\tanh(y\sqrt{1-M^2}).
\]

Les architectures et domaines spatiaux sont adaptés à chaque chart.

## 13. Résidus physiques et supervision

Dans la formulation standard :

\[
\mathcal R_p=p_y-q,
\]

\[
\mathcal R_q
=
q_y-\frac{2U'}{U-c}q
-\alpha^2[1-M^2(U-c)^2]p.
\]

Dans la formulation mise à l'échelle :

\[
\mathcal R_p^Q=\frac{p_y}{\alpha}-Q,
\]

\[
\mathcal R_q^Q
=
Q_y-\frac{2U'}{U-c}Q
-\alpha[1-M^2(U-c)^2]p.
\]

Les conditions aux limites sont adaptées à chaque représentation.

La loss physique combine :

- Compatibilité pression/dérivée.
- Équation différentielle.
- Décroissance asymptotique.
- Normalisation centrale.
- Contraintes centrales.
- Parité.

Les pondérations physiques détaillées sont propres aux charts et conservées dans leurs configurations.

La supervision modale utilise toujours la pression et la dérivée physique \(q\), même lorsque le réseau prédit \(Q\).

Les références de pression et de dérivée sont divisées par le même facteur complexe \(p^{ref}(0)\).

Pour \(f\in\{p,q\}\), la loss de supervision est :

\[
\mathcal L_f
=
\frac1B\sum_{b=1}^{B}
\frac{
\langle|f_b^{pred}-f_b^{ref}|^2\rangle
}{
\max(\langle|f_b^{ref}|^2\rangle,10^{-10})
}.
\]

La loss spectrale est :

\[
\mathcal L_{c_i}
=
\frac1{N_c}\sum_j
\left(
\frac{c_{i,j}^{pred}-c_{i,j}^{ref}}
{\max(|c_{i,j}^{ref}|,0.05)}
\right)^2.
\]

## 14. Échantillonnage pendant l'entraînement

La supervision modale utilise :

- Deux profils classiques distincts par étape.
- 64 positions spatiales dans \(|y|\leq12\).
- 64 positions dans la grille complète de référence.
- Échantillonnage spatial avec remise.
- Aucun masque d'amplitude pendant l'entraînement.

Toutes les ancres spectrales locales sont utilisées à chaque étape de préentraînement spectral et d'optimisation conjointe.

Les collocations physiques sont générées sans labels classiques.

Suivant les charts :

- 4 096, 6 144 ou 8 192 collocations physiques intérieures par étape.
- Moitié dans le domaine spatial complet.
- Moitié dans une région centrale adaptée.
- 768 ou 1 024 points supplémentaires pour la parité.

## 15. Logique d'entraînement en trois étapes

### Étape 1 — Préentraînement modal avec valeur propre interpolée

Le réseau modal est d'abord entraîné en utilisant une approximation spectrale fixe, obtenue par interpolation IDW des ancres classiques locales.

La distance utilisée est :

\[
d_j^2
=
\left(\frac{M-M_j}{s_{M,k}}\right)^2+
\left(\frac{\eta-\eta_j}{s_{\eta,k}}\right)^2.
\]

Les poids sont :

\[
w_j=\max(d_j^2,10^{-18})^{-2}.
\]

La valeur interpolée est :

\[
c_i^{IDW}
=
\frac{\sum_jw_jc_{i,j}^{ref}}
{\sum_jw_j}.
\]

Si la distance quadratique minimale est inférieure à \(10^{-20}\), la valeur exacte de l'ancre est utilisée.

La loss est :

\[
\mathcal L_{\mathrm{modal}}
=
\mathcal L_{\mathrm{physics}}
+\mathcal L_p+\mathcal L_q.
\]

### Étape 2 — Préentraînement spectral

Le réseau modal est gelé.

Le réseau spectral est entraîné uniquement sur les valeurs propres des ancres locales :

\[
\mathcal L_{\mathrm{prefit}}=\mathcal L_{c_i}.
\]

### Étape 3 — Optimisation conjointe

La valeur propre interpolée est remplacée par la prédiction du réseau spectral dans les résidus physiques.

Les deux réseaux sont optimisés conjointement :

\[
\mathcal L_{\mathrm{joint}}
=
\mathcal L_{\mathrm{physics}}
+\mathcal L_p+\mathcal L_q
+1000\mathcal L_{c_i}.
\]

Le réseau spectral reçoit donc la supervision classique et l'information provenant des résidus physiques couplés au réseau modal.

## 16. Hyperparamètres d'optimisation subsoniques

Les trois étapes utilisent AdamW.

| Paramètre | Préentraînement modal | Préentraînement spectral | Joint |
|---|---:|---:|---:|
| LR modal | \(2\times10^{-4}\) | — | \(5\times10^{-5}\) |
| LR spectral | — | \(2\times10^{-4}\) | \(2\times10^{-4}\) |
| Weight decay | \(10^{-8}\) | \(10^{-10}\) | \(10^{-8}\) |
| Scheduler | Cosine | Aucun | Cosine |
| LR final / LR initial | 0.05 | — | 0.05 |
| Gradient clipping | 10 | Aucun | 10 |
| Nombre d'étapes | 18 000–45 000 | 3 000 | 18 000–45 000 |

Un chart utilise un LR modal initial de \(1.5\times10^{-4}\).

Les étapes modale et conjointe utilisent le même nombre de steps pour un chart donné.

Il n'y a pas de warmup.

Les checkpoints modal et joint sont sélectionnés selon la loss d'entraînement. Le préentraînement spectral conserve les poids terminaux.

L'atlas final utilise les checkpoints conjoints retenus, sans sélection par une loss de validation séparée.

## 17. Routage à l'inférence

Pour une coordonnée donnée :

1. Identifier les charts contenant la coordonnée.
2. Sélectionner le chart de plus petite aire.
3. Départager les égalités par la distance normalisée au centre.
4. Utiliser l'indice du chart comme dernier critère déterministe.

Une seule prédiction est conservée.

Aucun blending inter-chart n'est effectué.

Le routage ne dépend pas des références TEST.

## 18. Résultats de l'atlas subsonique

Le TEST historique comprend 2 000 coordonnées :

- 1 500 coordonnées globales.
- 10 coordonnées locales par chart, soit 500.

La séparation minimale TRAIN/TEST prescrite est 0,002 dans le plan \((M,\eta)\).

La séparation effectivement observée pour l'atlas canonique est 0,00207477.

Résultats de l'atlas canonique N720, seed 1234 :

- 1 984/2 000 réussites conjointes : 99,20 %.
- 2 000/2 000 réussites modales.
- 16 échecs uniquement spectraux.
- 10 des 16 échecs se situent à \(M>0.9\).
- Médiane de l'erreur absolue en \(c_i\) : \(9.66\times10^{-5}\).
- P95 de l'erreur absolue en \(c_i\) : \(1.77\times10^{-3}\).
- Médiane de l'erreur absolue en \(\omega_i\) : \(2.60\times10^{-5}\).
- Médiane de l'erreur relative en pression : \(1.43\times10^{-3}\).
- P95 de l'erreur relative en pression : \(8.07\times10^{-3}\).
- Overlaps minimaux de pression et de dérivée : 0,9844.

Étude exploratoire du budget d'ancres :

| Ancres | Réussites sur 2 000 | Taux |
|---:|---:|---:|
| 600 | 1 957 | 97,85 % |
| 650 | 1 972 | 98,60 % |
| 720 | 1 984 | 99,20 % |
| 750 | 1 983 | 99,15 % |
| 800 | 1 991 | 99,55 % |
| 850 | 1 991 | 99,55 % |

Une seconde étude croise trois budgets avec trois seeds :

| Ancres | Seed 1234 | Seed 2345 | Seed 3456 |
|---:|---:|---:|---:|
| 680 | 99,20 % | 99,20 % | 99,20 % |
| 720 | 99,20 % | 99,35 % | 99,40 % |
| 800 | 99,55 % | 99,45 % | 99,35 % |

Cela représente neuf configurations, soit 450 checkpoints locaux.

Les coordonnées TRAIN restent identiques entre les seeds d'un même budget.

Le TEST historique a été consulté pendant le développement. Il est disjoint du TRAIN, mais ne constitue pas un holdout indépendant.

---

# PARTIE V — ATLAS SUPERSONIQUE

## 19. Construction

L'atlas supersonique canonique contient :

- 17 experts locaux.
- 246 ancres classiques distinctes et complètes.
- 358 affectations locales.
- Entre 12 et 40 ancres par expert.
- 16 experts de formulation Riccati.
- Un expert en pression et dérivée directe.

Les trois réalisations étudiées utilisent les mêmes ancres et la même géométrie :

- REFERENCE, sélectionnée pendant le développement.
- SEED_2345.
- SEED_3456.

Cela représente 51 checkpoints locaux.

Les 246 ancres proviennent exclusivement des données déclarées TRAIN et autorisées comme ancres de supervision.

## 20. Architecture spectrale

Les entrées localement normalisées sont :

\[
(\hat\alpha,\hat\alpha^2,\hat\alpha^3,
\hat M,\hat M^2,\hat\alpha\hat M).
\]

Le réseau spectral utilise :

- Trois couches cachées.
- Largeur standard 96.
- Largeur 144 pour un expert adapté.
- Activations tanh.
- Initialisation Xavier normale et biais nuls.

Les sorties sont transformées selon :

\[
c_r=0.275+0.375\tanh(r_1),
\]

\[
c_i=10^{-6}+0.25\operatorname{sigmoid}(r_2).
\]

Ces transformations imposent des bornes numériques et la positivité de \(c_i\).

Attention : les bornes du réseau neuronal et celles du solveur classique ne sont pas identiques. Une projection est appliquée avant shooting lorsque nécessaire.

## 21. Architecture modale

La compactification spatiale est :

\[
y=\frac{3\xi}{1-\xi^2},
\qquad |\xi|\leq0.985.
\]

Les réseaux modaux utilisent :

- Coordonnées spatiales et spectrales normalisées.
- Terme croisé spectral.
- 12 harmoniques de Fourier.
- Deux sous-réseaux modaux.
- Sept couches cachées par sous-réseau.
- Largeur 256.
- Activations tanh.

Un gate appris dépendant de \((M,\alpha)\) combine les deux sous-réseaux internes.

Ce gate comporte deux couches cachées de largeur 32 et une sortie sigmoïde.

Il faut distinguer ce mélange interne de deux sous-réseaux du routage entre charts : les prédictions des différents charts ne sont pas mélangées.

Pour les 16 experts de Riccati, les sorties sont :

\[
\gamma=\kappa+i\chi,
\]

\[
\ell=\log\left|\frac{p(y)}{p(0)}\right|.
\]

J'utilise ici \(\chi\) pour la partie imaginaire de Riccati, afin de ne pas la confondre avec la dérivée physique \(q=p_y\).

La pression est reconstruite par :

\[
p(y)=
\exp\left[
\ell(y)+i\int_0^y\chi(s)\,ds
\right].
\]

La dérivée physique est :

\[
p_y=\gamma p.
\]

L'intégration de phase utilise une quadrature trapézoïdale cumulative. L'amplitude logarithmique est bornée à \([-70,70]\) avant exponentiation.

La normalisation impose \(p(0)=1\).

## 22. Résidus physiques supersoniques

La formulation Riccati utilise un résidu multiplié par \(U-c\), afin d'éviter une division explicite potentiellement problématique près des couches critiques :

\[
\mathcal R_\gamma
=
(U-c)
\left[
\gamma_y+\gamma^2
-\alpha^2(1-M^2(U-c)^2)
\right]-2U'\gamma.
\]

La compatibilité de l'amplitude logarithmique est :

\[
\mathcal R_\ell=\ell_y-\kappa.
\]

Des facteurs de normalisation adaptatifs sont utilisés dans les résidus et détachés du graphe de différentiation.

Les pondérations de la formulation Riccati sont :

- Parties réelle et imaginaire du résidu : 1.
- Compatibilité de l'amplitude : 5.
- Conditions aux limites : 10.

Pour l'expert de pression directe :

- Compatibilité : 5.
- Équation différentielle : 1.
- Conditions aux limites : 10.

## 23. Supervision supersonique

La supervision modale utilise 128 positions spatiales par eigenpair dans \(|y|\leq40\).

Pour la représentation Riccati, les erreurs sont normalisées par les écarts-types de référence avec les planchers suivants :

| Champ | Plancher |
|---|---:|
| \(\kappa\) | 0.02 |
| \(\chi\) | 0.02 |
| \(\ell\) | 0.5 |

Un masque conserve \(\ell>-12\).

Pour la représentation directe, les échelles RMS de référence utilisent les planchers :

- Pression : 0,10.
- Dérivée physique : 0,02.

Les poids des termes de supervision modale sont égaux à un.

La loss spectrale standard est :

\[
\mathcal L_{\mathrm{spec}}
=
\frac1{N_c}\sum_j
\left[
\left(\frac{\Delta c_r}{s_r}\right)^2+
\left(\frac{\Delta c_i}{s_i}\right)^2+
0.25
\left(
\log\frac{c_i^{pred}+10^{-6}}{c_i^{ref}+10^{-6}}
\right)^2
\right].
\]

Les échelles spectrales proviennent des plages de valeurs de référence aux nombres de Mach locaux, avec des planchers de 0,05 pour \(c_r\) et 0,02 pour \(c_i\).

Un expert utilise une normalisation modifiée :

\[
s_c=\min(0.10,\max(|c^{ref}|,0.05)).
\]

Pour cet expert, le poids spectral joint est également augmenté de 50 à 200.

## 24. Logique d'entraînement supersonique

Le pipeline diffère de celui du subsonique.

### Étape 1 — Préentraînement spectral

Le réseau spectral est ajusté sur les valeurs propres des ancres classiques :

\[
\mathcal L_{\mathrm{prefit}}=\mathcal L_{\mathrm{spec}}.
\]

### Étape 2 — Préentraînement modal

Le réseau spectral est gelé.

Ses prédictions sont utilisées dans les résidus physiques du réseau modal.

\[
\mathcal L_{\mathrm{modal}}
=
\mathcal L_{\mathrm{physics}}
+\mathcal L_{\mathrm{ref,modal}}.
\]

### Étape 3 — Optimisation conjointe

Les deux réseaux sont dégelés.

\[
\mathcal L_{\mathrm{joint}}
=
\mathcal L_{\mathrm{physics}}
+\mathcal L_{\mathrm{ref,modal}}
+\lambda_{\mathrm{spec}}\mathcal L_{\mathrm{spec}}.
\]

Le poids spectral standard est :

\[
\lambda_{\mathrm{spec}}=50.
\]

### Hyperparamètres standards

| Paramètre | Spectral | Modal | Joint |
|---|---:|---:|---:|
| Optimiseur | Adam | Adam | Adam |
| LR spectral | \(2\times10^{-4}\) | — | \(5\times10^{-5}\) |
| LR modal | — | \(10^{-4}\) | \(5\times10^{-5}\) |
| Itérations | 2 000 | 4 000 | 4 000 |

Les implémentations historiques récupérées n'utilisent ni scheduler ni gradient clipping.

Certaines adaptations locales incluent :

- Augmentation de la largeur spectrale.
- Préentraînement spectral porté à 6 000 itérations.
- Réduction des learning rates conjoints.

Les schedules historiques complets de deux experts sélectionnés n'ont pas été récupérés. Il ne faut pas leur attribuer les hyperparamètres standards par défaut.

### Collocations physiques

La configuration standard utilise :

- 1 024 points de collocation intérieurs.
- 96 échantillons de frontière.

Les collocations intérieures sont réparties entre :

- 40 % uniformes en \(\xi\).
- 25 % proches du centre de la couche de mélange.
- 25 % proches de la couche critique prédite.
- 10 % dans les champs lointains.

La position de la couche critique est estimée par :

\[
y_c=
\operatorname{arctanh}
[\operatorname{clip}(c_r,-0.98,0.98)].
\]

Cette stratégie dépend directement du profil \(U=\tanh(y)\) et ne doit pas être transposée sans modification au jet-sillage.

## 25. Routage supersonique

Le routage canonique est fondé sur la proximité des ancres TRAIN.

Pour chaque chart contenant la coordonnée cible, on calcule la distance minimale à ses ancres :

\[
d_j^2
=
\left(\frac{M-M_j}{\Delta M}\right)^2+
\left(\frac{\alpha-\alpha_j}{\Delta\alpha}\right)^2,
\]

avec :

\[
\Delta M=1,
\qquad
\Delta\alpha=0.31305.
\]

Le chart contenant l'ancre la plus proche est sélectionné.

Les égalités sont départagées par la distance normalisée au centre, puis par l'indice du chart.

Ce routeur est déterministe et n'utilise aucune valeur propre TEST.

La version canonique est la release nearest-anchor, et non l'ancienne version composite FIX1.

## 26. Résultats supersoniques

Pour la réalisation canonique REFERENCE :

- 1 879/2 000 réussites conjointes : 93,95 %.
- 1 880/2 000 réussites spectrales.
- 1 991/2 000 réussites modales.
- 112 échecs uniquement spectraux.
- Un échec uniquement modal.
- Huit échecs simultanément spectraux et modaux.

Principales erreurs :

| Métrique | Médiane | P95 |
|---|---:|---:|
| Erreur absolue \(c_r\) | \(1.477\times10^{-3}\) | \(7.722\times10^{-3}\) |
| Erreur absolue \(c_i\) | \(7.739\times10^{-4}\) | \(4.819\times10^{-3}\) |
| Erreur absolue \(\omega_i\) | \(1.106\times10^{-4}\) | \(1.109\times10^{-3}\) |
| Erreur relative en pression | \(1.109\times10^{-2}\) | \(3.361\times10^{-2}\) |

L'overlap minimal en pression est 0,99449.

L'overlap minimal de dérivée physique est 0,15900.

Les neuf échecs modaux proviennent exclusivement du critère d'overlap de la dérivée.

Résultats des trois réalisations :

| Réalisation | Réussites | Taux |
|---|---:|---:|
| REFERENCE | 1 879/2 000 | 93,95 % |
| SEED_2345 | 1 837/2 000 | 91,85 % |
| SEED_3456 | 1 886/2 000 | 94,30 % |

---

# PARTIE VI — PROTOCOLE COMMUN D'ÉVALUATION

## 27. Métriques spectrales

Pour les deux régimes :

\[
e_{c_i}^{abs}=|c_i^{pred}-c_i^{ref}|,
\]

\[
e_{c_i}^{reg}
=
\frac{|c_i^{pred}-c_i^{ref}|}
{\max(|c_i^{ref}|,0.05)},
\]

\[
e_{\omega_i}^{abs}
=
\alpha|c_i^{pred}-c_i^{ref}|.
\]

En supersonique :

\[
e_{c_r}^{abs}=|c_r^{pred}-c_r^{ref}|,
\]

\[
e_{c_r}^{reg}
=
\frac{|c_r^{pred}-c_r^{ref}|}
{\max(|c_r^{ref}|,0.05)}.
\]

Le plancher du dénominateur évite des erreurs relatives artificiellement divergentes près de zéro.

## 28. Métriques modales

La comparaison est réalisée sur une grille uniforme de 241 points :

\[
y\in[-12,12].
\]

Un masque conserve les points où l'amplitude de pression de référence est supérieure ou égale à 2 % de son maximum.

Un minimum de 32 points est requis.

Une différence historique est documentée :

- Pour l'inférence directe subsonique, le maximum est calculé sur la grille commune.
- Pour les shootings et les évaluations supersoniques, le maximum provient de la grille native de référence.

Les eigenmodes sont définis à un facteur complexe arbitraire près.

Un facteur d'alignement unique est calculé à partir de la pression :

\[
a^\star
=
\frac{\langle p^{pred},p^{ref}\rangle}
{\langle p^{pred},p^{pred}\rangle}.
\]

Le produit scalaire complexe conjugue son premier argument.

Le même facteur est appliqué à la pression et à sa dérivée.

Pour \(f\in\{p,p_y\}\) :

\[
e_f^{rel}
=
\frac{\|a^\star f^{pred}-f^{ref}\|_2}
{\|f^{ref}\|_2},
\]

\[
O_f=
\frac{|\langle f^{pred},f^{ref}\rangle|}
{\|f^{pred}\|_2\|f^{ref}\|_2}.
\]

Il ne faut pas aligner indépendamment la pression et la dérivée, car cela masquerait des incohérences physiques entre les deux champs.

## 29. Critères d'acceptation canoniques

| Critère | Seuil |
|---|---:|
| Erreur absolue \(c_i\) | ≤ 0.01 |
| Erreur régularisée \(c_i\) | ≤ 0.10 |
| Erreur absolue \(\omega_i\) | ≤ 0.002 |
| Erreur absolue \(c_r\), si applicable | ≤ 0.01 |
| Erreur régularisée \(c_r\), si applicable | ≤ 0.10 |
| Erreur relative de pression | ≤ 0.35 |
| Overlap de pression | ≥ 0.90 |
| Overlap de dérivée | ≥ 0.80 |

Cela donne six critères en subsonique et huit en supersonique.

Une réussite conjointe exige que tous les critères applicables soient satisfaits.

Les shootings doivent également passer les certificats numériques.

Les échecs de convergence, les mauvaises racines et les modes non certifiés restent dans les dénominateurs.

Attention : les seuils ne doivent pas être considérés comme universels. Leur transfert au jet-sillage doit être justifié par les échelles physiques, les variables évaluées et les caractéristiques modales.

---

# PARTIE VII — COMPARAISON PINN ET SHOOTING CLASSIQUE

## 30. Stratégies évaluées

Cinq stratégies sont désormais comparées :

1. PINN direct.
2. PINN-seeded shooting.
3. Random-seeded shooting.
4. Nearest-anchor-seeded shooting.
5. IDW-seeded shooting.

### PINN direct

Le réseau spectral prédit la valeur propre et le réseau modal prédit le mode associé.

Aucune résolution classique supplémentaire n'est effectuée.

### PINN-seeded shooting

Seule la prédiction spectrale du PINN initialise le solveur classique.

Le mode final est entièrement reconstruit par le solveur classique.

Le réseau modal n'intervient pas dans cette stratégie.

### Random-seeded shooting

La valeur propre initiale est tirée aléatoirement sans utilisation du réseau ni des labels de référence.

La composante imaginaire suit :

\[
\log(c_i^{(0)}/c_{i,\max})
\sim
\mathcal U(\log(5\times10^{-4}),\log(0.75)).
\]

Les bornes sont :

- \(c_{i,\max}=1\) en subsonique.
- \(c_{i,\max}=0.20\) en supersonique.

En supersonique :

\[
c_r^{(0)}\sim\mathcal U(0.02,0.60).
\]

Les trois seeds de shooting sont 11939, 24471 et 39077.

### Nearest-anchor-seeded shooting

La valeur propre de l'ancre TRAIN la plus proche, dans le chart sélectionné, initialise le même solveur classique.

### IDW-seeded shooting

La valeur propre initiale provient d'une interpolation inverse-distance des valeurs propres des ancres TRAIN du chart sélectionné.

Les deux dernières méthodes utilisent le même budget d'information classique que le PINN.

Aucune référence TEST n'entre dans la construction des initialisations.

## 31. Solveur de shooting du benchmark

Il faut distinguer ce solveur du générateur historique des références classiques.

Le benchmark utilise :

- Intégrateur DOP853.
- Optimisation least squares trust region reflective.
- Jacobien numérique à trois points.
- Paramétrisations logarithmique et linéaire mise à l'échelle de \(c_i\).
- Contrôle indépendant du résidu complexe de raccordement.
- Seuil spectral \(10^{-8}\).

Les cinq configurations numériques successives sont :

| Configuration | L | Raccordement | Max step | rtol | atol |
|---|---:|---:|---:|---:|---:|
| 1 | 20 | 1.0 | 0.50 | \(10^{-9}\) | \(10^{-11}\) |
| 2 | 30 | 1.0 | 0.25 | \(10^{-10}\) | \(10^{-12}\) |
| 3 | 40 | 1.0 | 0.20 | \(10^{-11}\) | \(10^{-13}\) |
| 4 | 30 | 0.5 | 0.20 | \(10^{-11}\) | \(10^{-13}\) |
| 5 | 30 | 1.5 | 0.20 | \(10^{-11}\) | \(10^{-13}\) |

Il s'agit de fallbacks numériques, et non de cinq initialisations indépendantes.

La recherche s'arrête à la première racine spectralement certifiée.

La reconstruction modale est ensuite effectuée à valeur propre fixée.

Le certificat modal compare les reconstructions nominale et stricte.

Il impose notamment :

- Résidus de raccordement inférieurs à \(10^{-6}\).
- Écart relatif en pression inférieur à \(10^{-3}\).
- Décroissance asymptotique.
- Amplitudes aux frontières inférieures à \(10^{-5}\).

Une racine numériquement valide peut ensuite échouer au scoring scientifique si elle ne correspond pas à l'eigenpair de référence.

## 32. Résultats historiques consolidés et nouvelles baselines

Résultats conjoints sur les TEST historiques :

| Méthode | Subsonique | Supersonique |
|---|---:|---:|
| PINN direct | 17 878/18 000 — 99,32 % | 5 602/6 000 — 93,37 % |
| Random-seeded | 4 580/6 000 — 76,33 % | 3 079/6 000 — 51,32 % |
| PINN-seeded | 17 991/18 000 — 99,95 % | 5 847/6 000 — 97,45 % |
| Nearest-anchor-seeded | 17 991/18 000 — 99,95 % | 5 877/6 000 — 97,95 % |
| IDW-seeded | 17 991/18 000 — 99,95 % | 5 754/6 000 — 95,90 % |

Les 18 000 évaluations neuronales subsoniques correspondent à neuf configurations de 2 000 coordonnées.

Les 6 000 évaluations neuronales supersoniques correspondent à trois configurations de 2 000 coordonnées.

Ces évaluations répètent les mêmes coordonnées physiques. Elles ne constituent donc pas autant d'observations statistiquement indépendantes.

Pour nearest anchor et IDW, 48 000 évaluations logiques ont été ramenées à 10 477 tentatives numériques distinctes après vérification de l'identité des initialisations et des entrées effectives du solveur.

Cette déduplication n'a pas réduit le nombre d'évaluations logiques utilisées pour les statistiques.

## 33. Conséquence scientifique des nouvelles baselines

Les résultats montrent que les PINNs ne sont pas systématiquement supérieurs aux interpolants classiques lorsqu'ils sont utilisés uniquement comme initialiseurs de shooting.

En subsonique, les trois stratégies d'initialisation informées obtiennent exactement le même taux de réussite conjointe.

En supersonique, nearest anchor atteint même un taux descriptif supérieur de 0,50 point à celui du PINN-seeded shooting.

En revanche, avant toute résolution classique, les prédictions spectrales des PINNs sont nettement plus précises que les interpolants :

| Initialisation brute | Subsonique | Supersonique |
|---|---:|---:|
| Nearest anchor | 41,88 % | 58,45 % |
| IDW | 56,02 % | 77,95 % |
| PINN | 99,32 % | 93,52 % |

Ces chiffres concernent uniquement l'acceptation spectrale avant shooting.

La contribution principale de l'article doit donc être recentrée sur :

- La prédiction directe d'eigenpairs complets.
- La précision de l'approximation spectrale.
- La qualité des modes complexes.
- La réduction du coût d'évaluation lorsque le shooting n'est pas nécessaire.
- La complémentarité éventuelle entre prédiction neuronale et solveur classique.

Il ne faut pas prétendre que le PINN améliore systématiquement la convergence du shooting par rapport à une initialisation classique informée.

---

# PARTIE VIII — BENCHMARK COMPUTATIONNEL

## 34. Mesures réalisées

Un benchmark computationnel complémentaire a été réalisé sur CPU.

Il comprend :

- Les 450 checkpoints subsoniques.
- Les 51 checkpoints supersoniques.
- 24 000 requêtes neuronales physiques.
- Sept répétitions par requête.
- 168 000 répétitions d'inférence au total.

Les mesures distinguent les inférences spectrale et modale, le routage et les opérations de reconstruction.

Les timings classiques distinguent notamment :

- La préparation de l'initialisation.
- La recherche spectrale.
- La reconstruction modale à valeur propre fixée.
- Les certifications.
- Les fallbacks numériques.
- Les coûts d'orchestration éventuellement présents dans les mesures historiques.

Un benchmark de reconstruction à racine fixée a été réalisé pour compléter les timings historiques de recherche spectrale.

En subsonique, 22 581 racines de shooting certifiées ont été concernées.

En supersonique, 8 966 racines ont été acceptées spectralement, dont 8 928 évaluées modalement.

Les résultats du benchmark T1/T2 sont disponibles dans le dépôt ARTICLE_KH. Il faut reprendre les tableaux numériques validés pour toute affirmation précise concernant les accélérations.

Ne pas inventer de facteur de speedup.

## 35. Complément de chronométrage nearest anchor et IDW

Les nouvelles campagnes de shooting ont conservé leurs temps de calcul.

| Méthode | Médiane | P95 |
|---|---:|---:|
| Subsonique nearest anchor | 0,792 s | 0,989 s |
| Subsonique IDW | 0,792 s | 0,999 s |
| Supersonique nearest anchor | 1,254 s | 1,826 s |
| Supersonique IDW | 1,222 s | 3,353 s |

Il reste à mesurer proprement le coût de préparation des initialisations nearest anchor et IDW, et à vérifier la compatibilité des périmètres de chronométrage avec T1/T2.

Le protocole proposé utilise le même environnement CPU, les mêmes coordonnées, les mêmes ancres et sept répétitions.

Aucun nouveau shooting global n'est prévu uniquement pour obtenir ces timings, sauf si l'audit démontre que les mesures existantes ne sont pas comparables.

---

# PARTIE IX — CAMPAGNES COMPLÉMENTAIRES ACTUELLES

Cette nouvelle nomenclature P0–P12 désigne les études complémentaires de consolidation de l'article, distinctes des expériences neuronales historiques P1/P2/P3.

État de référence : 15 décembre 2026.

## 36. P0 complémentaire — Préservation et reproductibilité

Les résultats historiques, les checkpoints, les configurations et les références sont conservés sans modification destructive.

Les dépendances sont vérifiées par empreintes SHA-256.

Les releases canoniques subsonique et supersonique sont figées.

Les 501 checkpoints des configurations finales ont été vérifiés.

Les nouvelles études doivent utiliser des répertoires versionnés et ne jamais écraser les résultats historiques.

## 37. P1 complémentaire — Baselines nearest anchor et IDW

Cette expérience est terminée scientifiquement, à l'exception du complément de chronométrage des initialisations.

Elle comprend :

- Reconstruction exacte des ensembles TRAIN.
- Vérification des architectures et configurations.
- Vérification des routeurs canoniques.
- Génération des initialisations nearest anchor et IDW.
- Contrôle de l'absence de fuite TEST.
- 10 477 shootings distincts.
- 48 000 évaluations logiques.
- Scoring spectral et modal complet.

Release :

`KH_P1_FINAL_SCORING_V1`

Les résultats sont donnés dans la partie VII.

Aucun nouvel entraînement n'a été réalisé.

## 38. P2 complémentaire — Validation indépendante

Cette expérience est en cours.

Le TEST historique n'est pas un holdout indépendant puisqu'il a été examiné pendant le développement.

Nous avons donc généré un nouvel ensemble après gel des modèles :

- 1 000 nouvelles coordonnées subsoniques.
- 1 000 nouvelles coordonnées supersoniques.
- 200 coordonnées de réserve par régime.

Les coordonnées sont générées par Sobol, indépendamment des erreurs et des prédictions neuronales.

Une distance minimale normalisée de \(10^{-3}\) est imposée vis-à-vis des ensembles TRAIN et TEST connus.

Les exclusions complémentaires ont été vérifiées sur les datasets historiques accessibles, y compris les splits des datasets supersoniques et les références subsoniques supplémentaires.

Aucune coordonnée candidate n'a été rejetée après cette vérification.

Aucune coordonnée de réserve n'a été utilisée.

La certification d'exclusion concerne le périmètre historique audité ; elle ne prétend pas couvrir des ablations anciennes dont les sources ne seraient pas disponibles.

### Construction indépendante des références

La génération classique ne doit pas utiliser les prédictions PINN.

En subsonique :

- Résolution historique aux trois niveaux R0/R1/R2.
- Recherches depuis deux témoins classiques distincts.
- Raffinement spectral strict.
- Reconstructions modales nominale et stricte.
- Contrôle local de cohérence de branche.

En supersonique :

- Trois résolutions spectrales.
- Deux reconstructions modales.
- Deux continuations classiques depuis des témoins distincts.
- Contrôle de cohérence spectrale et locale de branche.

Les deux campagnes de 1 000 coordonnées sont terminées.

Résultats :

| Statut | Subsonique | Supersonique |
|---|---:|---:|
| Contrôle local de branche réussi | 999 | 958 |
| Continuation à examiner | 0 | 30 |
| Spectre non résolu au sens du protocole | 0 | 12 |
| Absence de racine certifiée depuis un témoin | 1 | 0 |

Il reste 43 coordonnées difficiles à examiner.

Une campagne corrective est préparée avec quatre témoins classiques par point et des continuations plus fines.

Les coordonnées restent figées, même lorsqu'une référence ne peut pas être certifiée.

Les seuils ne seront pas modifiés pour augmenter artificiellement le taux de certification.

Les nouvelles références ne sont pas encore définitivement libérées pour le scoring.

### Évaluations prévues après gel des références

| Méthode | Subsonique | Supersonique |
|---|---:|---:|
| PINN direct, toutes configurations | 9 000 | 3 000 |
| PINN-seeded, trois réalisations principales | 3 000 | 3 000 |
| Random-seeded, trois seeds | 3 000 | 3 000 |
| Nearest-anchor-seeded | 1 000 | 1 000 |
| IDW-seeded | 1 000 | 1 000 |

Soit 12 000 inférences neuronales et jusqu'à 16 000 évaluations logiques de shooting.

En subsonique, les trois réalisations N720 seront utilisées pour la comparaison de shooting ; les autres budgets seront d'abord évalués en inférence directe.

Ce plan reste à exécuter. Aucun résultat de performance neuronale sur ce nouveau TEST n'est encore disponible.

## 39. P3 complémentaire — Benchmark computationnel

La campagne principale T1/T2 est terminée.

Les assets, tableaux et figures correspondants sont disponibles.

Le complément de chronométrage des initialisations classiques reste à effectuer.

## 40. P4 complémentaire — Sensibilité aux seuils

Trois jeux de seuils ont été appliqués aux résultats historiques.

| Critère | Strict | Canonique | Permissif |
|---|---:|---:|---:|
| Erreur absolue \(c_i\) et \(c_r\) | 0.005 | 0.01 | 0.02 |
| Erreur régularisée | 0.05 | 0.10 | 0.20 |
| Erreur absolue \(\omega_i\) | 0.001 | 0.002 | 0.004 |
| Erreur relative de pression | 0.10 | 0.35 | 0.50 |
| Overlap de pression minimal | 0.90 | 0.90 | 0.90 |
| Overlap de dérivée minimal | 0.95 | 0.80 | 0.70 |

Résultats :

| Régime et méthode | Strict | Canonique | Permissif |
|---|---:|---:|---:|
| Subsonique PINN direct | 97,18 % | 99,32 % | 99,78 % |
| Subsonique PINN-seeded | 99,95 % | 99,95 % | 99,95 % |
| Subsonique random | 76,33 % | 76,33 % | 76,33 % |
| Supersonique PINN direct | 75,70 % | 93,37 % | 97,88 % |
| Supersonique PINN-seeded | 97,45 % | 97,45 % | 97,45 % |
| Supersonique random | 51,32 % | 51,32 % | 51,32 % |

Les résultats montrent une sensibilité importante des prédictions directes supersoniques au niveau d'exigence spectral.

La même analyse devra être appliquée aux nouvelles baselines si nécessaire pour la rédaction finale.

## 41. P5 complémentaire — Analyse des échecs

Les échecs sont distingués selon :

- Absence de convergence spectrale.
- Échec de reconstruction modale.
- Échec de certification numérique.
- Racine certifiée mais différente de la référence.
- Erreur spectrale du PINN.
- Erreur modale du PINN.
- Erreurs conjointes.

En subsonique, les trois stratégies informées de shooting échouent sur la même coordonnée historique :

`T2000_0159`

Avec approximativement :

\[
M=0.970209,
\quad
\alpha=0.236128,
\quad
\eta=0.974646,
\]

\[
c_i^{ref}=0.020776,
\qquad
c_i^{shooting}=0.082319.
\]

Les overlaps modaux restent élevés, autour de 0,98.

Ce résultat suggère un problème local de structure spectrale ou de sélection de racine, qui doit encore être caractérisé.

En supersonique, parmi les 54 évaluations où le PINN direct réussit mais le PINN-seeded échoue :

- 30 correspondent à une absence de racine convergée.
- 24 correspondent à une reconstruction modale non certifiée.

## 42. P6 complémentaire — Précision des dérivées

Cette étude reste à finaliser.

L'overlap de la dérivée est invariant par changement d'amplitude complexe et ne suffit donc pas à garantir la précision de la dérivée physique.

Il faut également étudier :

\[
e_{p_y}
=
\frac{\|a^\star p_y^{pred}-p_y^{ref}\|_2}
{\|p_y^{ref}\|_2}.
\]

Le facteur complexe doit rester celui obtenu à partir de la pression.

Il faut aussi mesurer la compatibilité entre la dérivée physique calculée par différentiation automatique de la pression et la sortie dérivée prédite indépendamment.

L'erreur relative de pression après alignement optimal et l'overlap de pression ne constituent pas deux mesures indépendantes :

\[
e_p^2=1-O_p^2.
\]

Cette redondance doit être discutée.

## 43. P7 complémentaire — Structure spectrale et branches

Étude ciblée des zones dans lesquelles plusieurs racines peuvent exister ou dans lesquelles le solveur converge vers un eigenpair inattendu.

Cette étude devra utiliser des recherches classiques indépendantes des prédictions neuronales.

L'objectif est de distinguer :

- Les difficultés d'optimisation.
- Les erreurs des références historiques.
- Les effets de troncature du domaine.
- Les bifurcations et coexistences de branches.
- Les difficultés de continuation.
- Les changements de structure modale.

L'identité globale des branches n'est pas encore démontrée.

## 44. P8 complémentaire — Précision des références classiques

Une première investigation est terminée.

En subsonique, l'erreur spectrale médiane du PINN-seeded shooting vis-à-vis des références historiques est d'environ :

\[
8.82\times10^{-6}.
\]

Le passage de R0 à R2 ne suffit pas à expliquer cet écart.

La génération de nouvelles références strictes dans P2 montre déjà que les anciennes références peuvent présenter des écarts vis-à-vis des racines strictement certifiées, malgré un excellent accord entre tolérances R0/R1/R2.

Sur les 999 nouveaux points subsoniques ayant passé le contrôle local de branche, les écarts R2/strict en \(c_i\) sont :

- Médiane : \(9.11\times10^{-6}\).
- P95 : \(1.88\times10^{-5}\).
- Maximum : \(4.31\times10^{-5}\).

Ces résultats sont en cours de consolidation.

Ils ne justifient pas de modifier silencieusement le référentiel historique.

## 45. P9 complémentaire — Ablation data-only

Cette expérience n'a pas encore été réalisée.

Elle doit permettre d'isoler la contribution des contraintes physiques par rapport à celle de la supervision classique et de l'architecture.

Le protocole devra contrôler :

- Les mêmes ancres.
- Les mêmes architectures autant que possible.
- Les mêmes initialisations.
- Le même budget d'optimisation ou un budget équitable justifié.
- La suppression des résidus physiques.
- Une évaluation identique.

Il ne faut pas déduire la supériorité du physics-informed sur le data-only à partir des seules comparaisons nearest anchor et IDW.

## 46. P10 complémentaire — Continuité entre experts

L'atlas sélectionne un expert unique.

Les charts se recouvrent, mais la continuité aux changements d'expert n'est pas automatiquement garantie.

Il faut quantifier :

- Les écarts spectraux entre experts voisins.
- Les écarts modaux après alignement complexe.
- Les discontinuités potentielles du routeur.
- Les effets du changement de chart.
- Les différences entre zones internes et zones de recouvrement.

Cette analyse est encore à réaliser.

## 47. P11 complémentaire — Coût de construction

L'accélération en inférence doit être distinguée du coût initial :

- Construction des références classiques TRAIN.
- Entraînement de tous les experts.
- Préentraînements.
- Optimisations conjointes.
- Études exploratoires et configurations abandonnées.
- Stockage.
- Coût amorti par requête.
- Nombre de requêtes nécessaire pour rentabiliser la construction.

Cette étude reste à consolider.

## 48. P12 complémentaire — Consolidation éditoriale

L'objectif final est d'intégrer les expériences précédentes dans l'article et ses Supplementary Materials.

Les résultats historiques et les nouvelles validations indépendantes doivent être présentés séparément.

Les résultats négatifs doivent être conservés.

Aucune amélioration ne doit être attribuée aux PINNs sans comparaison appropriée.

---

# PARTIE X — AUDIT À RÉALISER SUR LE PROJET JET-SILLAGE

## 49. Contexte spécifique du projet Part III

Le projet jet-sillage doit rester distinct du projet couche de mélange.

Il comprend notamment deux branches spectrales, désignées historiquement par A et B.

Une contrainte scientifique importante a été imposée pour leur comparaison :

- Exactement 42 ancres classiques complètes par branche dans l'étude à budget strict.
- Les mêmes 42 coordonnées doivent fournir les labels spectraux et modaux.
- Aucune référence exclusivement spectrale supplémentaire ne doit entrer dans les gradients.
- Aucune référence supplémentaire ne doit influencer les mécanismes de sélection ou de garde-fou de cette comparaison stricte sans être comptabilisée.
- Les collocations physiques sans labels classiques restent autorisées.

Il faut toutefois vérifier la provenance complète des checkpoints parents.

Certaines anciennes configurations de la branche B ont utilisé 128 références spectrales supplémentaires. Elles ne peuvent pas être présentées comme des modèles ayant exclusivement bénéficié de 42 ancres si leurs poids, leur sélection ou leurs descendants conservent une dépendance à ces références.

Les configurations A42/B42, les expériences multi-experts et les releases ultérieures doivent être distinguées.

Ne considère pas les 42 ancres comme le budget définitif de toutes les configurations jet-sillage : ce budget correspond à une comparaison expérimentale particulière.

## 50. Premier travail : reconstituer le protocole réel du jet-sillage

Commence par reconstruire ce que j'ai effectivement réalisé.

Ne lance aucun nouvel entraînement ni calcul classique avant d'avoir établi cette reconstruction.

Je veux connaître précisément :

### A. Formulation physique

- Profil de vitesse exact.
- Paramètres physiques et domaines étudiés.
- Adimensionnement.
- Équation spectrale.
- Définitions de \(c_r\), \(c_i\) et \(\omega_i\).
- Conditions aux limites.
- Conditions centrales.
- Symétries.
- Définition des branches A et B.
- Éventuelles contraintes de parité.
- Couches critiques et asymptotes.
- Différences fondamentales avec la couche de mélange.

### B. Références classiques

- Solveurs réellement utilisés.
- Méthodes de recherche de racines.
- Critères de continuation.
- Stratégies d'identification des branches.
- Domaines spatiaux.
- Tolérances d'intégration.
- Résidus de raccordement.
- Certifications spectrales et modales.
- Études de convergence.
- Nombre exact de références.
- Distinction entre données historiques et références finalement retenues.
- Qualité des références près des transitions et singularités.

### C. Budget de supervision

Pour chaque configuration et chaque branche, identifier :

- Nombre d'ancres spectrales distinctes.
- Nombre d'ancres modales distinctes.
- Intersection exacte des coordonnées.
- Nombre d'ancres classiques complètes.
- Affectations multiples à des experts.
- Références provenant des checkpoints parents.
- Références utilisées dans les garde-fous.
- Références utilisées pour la sélection des checkpoints.
- Références utilisées pendant le développement.
- Collocations physiques sans labels.
- Budgets réellement cumulés au cours de l'historique.

Je veux une comptabilisation de l'information classique réellement utilisée, pas uniquement du nombre de lignes du dataset final.

### D. Architectures neuronales

Pour chaque modèle final :

- Nombre de réseaux spectraux.
- Nombre de réseaux modaux.
- Entrées normalisées.
- Encodages spectraux.
- Encodages spatiaux.
- Fourier features.
- Profondeurs.
- Largeurs.
- Activations.
- Paramétrisations des valeurs propres.
- Représentations de pression, Riccati et dérivées.
- Formulations mises à l'échelle.
- Éventuels gates ou architectures multi-experts.
- Nombre de paramètres entraînables.
- Contraintes imposées exactement et contraintes imposées par loss.

### E. Entraînement

Reconstituer l'ordre exact des étapes :

- Initialisation.
- Préentraînement spectral.
- Préentraînement modal.
- Utilisation éventuelle d'une valeur propre interpolée.
- Gel et dégel des paramètres.
- Optimisation conjointe.
- Adam ou AdamW.
- L-BFGS.
- Learning rates.
- Schedulers.
- Gradient clipping.
- Nombre d'epochs et de steps.
- Nombre d'évaluations de closure L-BFGS, si disponible.
- Batch sizes.
- Collocations.
- Échantillonnage spatial.
- Seeds.
- Poids de loss.
- Normalisation des pertes.
- Critères d'arrêt.
- Mécanismes de garde-fou.
- Checkpoints parents et checkpoints retenus.

Les étapes Adam et L-BFGS ne doivent pas être considérées comme équivalentes en coût ou en nombre d'évaluations.

### F. Routage et généralisation

Déterminer :

- La logique de partition du domaine.
- Les recouvrements entre experts.
- Les ancres propres et partagées.
- Les collocations propres et partagées.
- Le choix de l'expert en inférence.
- L'utilisation éventuelle d'informations de référence.
- La continuité entre experts.
- Les comportements aux frontières.
- Les capacités d'extrapolation.
- La robustesse aux changements de seeds.

### G. Évaluation scientifique

Identifier :

- Les coordonnées TEST historiques.
- Leur séparation avec le TRAIN.
- Leur utilisation éventuelle pendant le développement.
- Les éventuels holdouts réellement indépendants.
- La grille spatiale de comparaison.
- Le masque d'amplitude.
- L'alignement complexe.
- Les seuils spectraux.
- Les seuils modaux.
- Les métriques de dérivée.
- La définition du succès conjoint.
- La gestion des erreurs numériques.
- Les dénominateurs exacts.

### H. Comparaisons avec les méthodes classiques

Vérifier si les expériences jet-sillage disposent de comparaisons équitables entre :

- PINN direct.
- PINN-seeded shooting.
- Random-seeded shooting.
- Nearest-anchor-seeded shooting.
- IDW-seeded shooting.
- Data-only, si disponible.

Pour toutes les méthodes de shooting, vérifier que les différences proviennent réellement de l'initialisation, et non de changements de solveur, de tolérances, de reconstruction ou de certification.

## 51. Deuxième travail : établir une matrice d'harmonisation

Produis un tableau de comparaison comportant les colonnes suivantes :

| Élément méthodologique | Couche de mélange subsonique | Couche de mélange supersonique | Jet-sillage branche A | Jet-sillage branche B | Écart identifié | Justification | Action requise |

Pour chaque écart, utilise l'une des classifications :

- COHÉRENT.
- DIFFÉRENCE PHYSIQUEMENT JUSTIFIÉE.
- DIFFÉRENCE NUMÉRIQUEMENT JUSTIFIÉE.
- DIFFÉRENCE DE BUDGET À DOCUMENTER.
- INCOHÉRENCE MÉTHODOLOGIQUE.
- INFORMATION MANQUANTE.
- RISQUE DE FUITE DE DONNÉES.
- RISQUE DE COMPARAISON INÉQUITABLE.
- EXPÉRIENCE COMPLÉMENTAIRE NÉCESSAIRE.

Je ne souhaite pas harmoniser artificiellement des méthodes qui sont adaptées à des problèmes physiques différents.

Par exemple :

- Un jet-sillage peut nécessiter d'autres conditions de symétrie.
- Une représentation Riccati peut être appropriée pour une branche et problématique pour une autre.
- Le centre spatial peut être un mauvais point de normalisation pour certains modes.
- Les couches critiques peuvent être multiples.
- Un domaine spatial de comparaison différent peut être nécessaire.
- Les nombres d'ancres peuvent différer en raison de la complexité de la branche.
- Les architectures peuvent être différentes si cela est justifié et documenté.

En revanche, les standards de certification, de transparence des budgets, de séparation des données et de comparaison des méthodes doivent rester cohérents.

## 52. Troisième travail : identifier les expériences complémentaires nécessaires

À partir de l'audit, établis une roadmap priorisée pour le jet-sillage.

Je veux distinguer :

### Priorité 1 — Indispensable

Les expériences nécessaires pour garantir la validité des conclusions scientifiques.

Par exemple :

- Certification classique insuffisante.
- Références potentiellement associées à la mauvaise branche.
- Fuite d'information entre TRAIN et TEST.
- Budget de supervision mal comptabilisé.
- Comparaison A/B inéquitable.
- Métriques modales incompatibles.
- Absence d'une comparaison classique essentielle.

### Priorité 2 — Fortement recommandée

Les expériences améliorant significativement la robustesse :

- Sensibilité aux seeds.
- Sensibilité au nombre d'ancres.
- Sensibilité aux seuils.
- Holdout indépendant.
- Baselines nearest anchor et IDW.
- Benchmark computationnel.
- Analyse des échecs et des dérivées.

### Priorité 3 — Compléments utiles

Les expériences approfondissant l'analyse :

- Ablations architecturales.
- Études fines de continuité.
- Analyses détaillées de capacité.
- Coût amorti.
- Investigations locales supplémentaires des branches.

Pour chaque expérience proposée, indique :

- Question scientifique.
- Hypothèse testée.
- Données nécessaires.
- Modèles nécessaires.
- Calculs déjà disponibles.
- Calculs réellement manquants.
- Possibilité de réutiliser les résultats existants.
- Coût CPU/GPU estimé à partir des campagnes disponibles.
- Critère d'acceptation.
- Apport attendu pour l'article.

Je souhaite minimiser les nouveaux entraînements et réutiliser autant que possible les calculs historiques.

## 53. Contraintes impératives de travail

1. Ne jamais inventer un hyperparamètre, un résultat ou une configuration manquante.

2. Ne pas déduire les paramètres d'une release finale à partir d'une ancienne expérience ressemblante.

3. Vérifier la provenance et l'identité des checkpoints réellement utilisés.

4. Ne pas confondre une ancre classique complète, une référence spectrale seule et une collocation physique.

5. Comptabiliser l'information héritée des préentraînements et des checkpoints parents.

6. Ne pas modifier les modèles après observation des résultats d'un holdout indépendant.

7. Ne pas utiliser les prédictions PINN pour sélectionner les références classiques censées les évaluer indépendamment.

8. Ne pas confondre convergence numérique, identification de branche et réussite scientifique.

9. Ne pas exclure silencieusement les échecs des dénominateurs.

10. Ne pas comparer des taux sans vérifier les populations, les seuils, les budgets et les méthodes de certification.

11. Ne pas considérer les répétitions d'une même coordonnée entre seeds ou configurations comme des observations indépendantes.

12. Ne pas affirmer que le physics-informed surpasse le data-only sans ablation appropriée.

13. Ne pas affirmer que le PINN-seeded surpasse les interpolants classiques sans résultats le démontrant.

14. Ne supprimer aucun fichier historique.

15. Ne lancer aucun nouvel entraînement ni campagne lourde avant validation explicite du plan expérimental.

## 54. Sources de référence et traçabilité

Pour vérifier les informations concernant la couche de mélange, les sources principales sont :

- Le dépôt local `~/Documents/ARTICLE_KH`.
- Le manuscrit et les Supplementary Materials du 14 décembre 2026.
- Les releases canoniques subsonique et supersonique.
- Les configurations des 501 checkpoints finaux.
- `KH_P1_FINAL_SCORING_V1`.
- Les archives de provenance des ensembles TRAIN.
- Les résultats P4 harmonisés.
- Les résultats de chronométrage T1/T2.
- `KH_P2_COORDINATE_FREEZE_V1`.
- Les campagnes P2 classiques subsonique et supersonique.
- `KH_P2_REFERENCE_REVIEW_V2`.

Pour le jet-sillage, il faudra utiliser les sources du projet Part III et non les configurations de la couche de mélange pour établir ses paramètres réels.

## 55. Livrable attendu

Je veux un audit approfondi du projet jet-sillage, avec :

1. Une reconstitution exhaustive du protocole réellement exécuté.
2. Une comparaison avec les deux régimes de l'article couche de mélange.
3. Une vérification des budgets classiques et de la provenance des modèles.
4. Une identification des différences scientifiquement justifiées.
5. Une identification des incohérences à corriger.
6. Une matrice d'harmonisation.
7. Une liste des expériences déjà suffisantes.
8. Une liste priorisée des expériences complémentaires réellement nécessaires.
9. Une proposition de protocole scientifique final pour le jet-sillage.
10. Un plan de mise en œuvre limitant les recalculs inutiles.

Commence par analyser ce que nous avons déjà réalisé sur les branches A et B. Recherche les informations dans les scripts, les configurations, les historiques et les résultats existants.

Ne commence pas directement à modifier ou relancer les expériences.

L'objectif est de garantir que le projet jet-sillage possède un niveau de rigueur scientifique comparable à celui de l'article couche de mélange, tout en respectant les différences physiques entre les deux configurations.