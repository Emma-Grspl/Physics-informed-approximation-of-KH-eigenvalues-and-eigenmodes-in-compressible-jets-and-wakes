import pathlib,json,os,collections,csv,stat
B=pathlib.Path('/private/tmp/jet_sillage_audit');O=pathlib.Path('/Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE');C=O/'documentation/consolidation'
sel=json.loads((B/'selected.json').read_text());selection={r['destination']:r for r in sel};cats=collections.Counter();unique_cats=collections.Counter();used=set()
for r in sel:
 if r['kind']=='file':
  cats[r['category']]+=r['size']
  if r['sha256'] not in used:unique_cats[r['category']]+=r['size'];used.add(r['sha256'])
def measure(root):
 seen=set();files=[];logical=allocated=unique=0
 for base,ds,fs in os.walk(root,followlinks=False):
  for n in fs:
   p=pathlib.Path(base)/n;s=p.lstat()
   if not stat.S_ISREG(s.st_mode):continue
   logical+=s.st_size;key=(s.st_dev,s.st_ino)
   if key not in seen:allocated+=s.st_blocks*512;unique+=s.st_size;seen.add(key)
   files.append((str(p.relative_to(root)),s.st_size,key,s.st_blocks*512))
 return dict(logical_bytes=logical,inode_unique_bytes=unique,allocated_file_bytes=allocated,regular_paths=len(files),unique_inodes=len(seen)),files
sources={};allsource={}
for name in ['Part_III','Part_III_JEAN_ZAY_20261223']:
 sources[name],fs=measure(O.parent/name)
 for p,n,key,blocks in fs:allsource[key]=(n,blocks)
final,fs=measure(O);tmp,_=measure(B);groups=collections.Counter()
for p,n,k,a in fs:groups[p.split('/')[0]]+=n
model=[r for r in sel if r['kind']=='file' and pathlib.Path(r['destination']).suffix in ['.pt','.pth','.ckpt']]
data=[r for r in sel if r['kind']=='file' and (r['destination'].startswith(('reproduction/stage/assets/','reproduction/stage/classical_ref/','results/classical_references/','results/ablations/PARTIII_P9_PREP_RUN_')))]
def sizes(rr):return dict(logical=sum(r['size'] for r in rr),unique_sha=sum({r['sha256']:r['size'] for r in rr}.values()),paths=len(rr))
def why(p):
 if p.startswith('documentation/consolidation/'):
  return 'Audit exhaustif demandé : inventaire, traçabilité, rétention et récupération sans conserver les archives brutes.'
 if 'RESOLUTION.csv' in p or 'MANIFEST_REFERENCES.csv' in p or 'DEPENDENCIES.csv' in p:
  return 'Preuve exhaustive de réconciliation/filiation : homonymes, références historiques et identité par contenu; sceau ou audit de sélection conservé.'
 if p.endswith('.sqlite'):
  return 'Banque compacte classique et état de migration : provenance des géométries, racines et diagnostics; état de migration distinct, non supposé redondant.'
 if '/PREDICTIONS.npz' in p or 'PREDICTIONS.npz' in p:
  return 'Champs de pression/dérivée figés : replay des métriques, interfaces, analyses pointwise et futures figures sans nouvelle inférence.'
 if 'MODES' in p or 'BANK/' in p:
  return 'Modes et dérivées de référence/solution nécessaires au scoring, à la certification et aux futures figures.'
 if 'DIAGNOSTICS' in p or 'RESULTS.jsonl' in p:
  return 'Diagnostics exhaustifs, certification, raffinements et échecs : empêcher une sélection favorable et permettre l’audit des pipelines.'
 if 'POINTWISE.csv' in p:
  return 'Résultats au point : seeds, dénominateurs, pipelines et échecs nécessaires aux tableaux, comparaisons et figures.'
 if p.endswith(('.pt','.pth','.ckpt')):
  return 'Poids retenus, parents ou ablation liée au sceau et à la filiation; identité et rôle dans MODEL_REGISTRY.'
 if '/_release/evidence/' in p or p.startswith('documentation/'):
  return 'Preuve de provenance ou audit utile aux choix du protocole et à la sélection; contenu distinct vérifié par empreinte.'
 return 'Artefact du périmètre figé sélectionné; motif de sélection et catégorie dans PATH_MAPPING; conservé pour dépendances/replay ou preuve.'
large=[dict(path=p,bytes=n,category=selection.get(p,{}).get('category','D_GENERATED_AUDIT'),justification=why(p)) for p,n,k,a in sorted(fs,key=lambda x:x[1],reverse=True) if n>=20_000_000]
with (C/'LARGE_FILES.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=['path','bytes','category','justification']);w.writeheader();w.writerows(large)
report={'measured_at':'2026-12-24','unit':'bytes; decimal GB=1e9; GiB=2**30','sources':sources,'source_combined_unique_bytes':sum(x[0] for x in allsource.values()),'source_combined_allocated_file_bytes':sum(x[1] for x in allsource.values()),'historical_store_transfer_bytes':21324175360,'publication':final,'selected_category_logical_bytes':dict(cats),'selected_unique_content_bytes':sum(unique_cats.values()),'models':sizes(model),'scientific_input_data':sizes(data),'top_level_logical_bytes':dict(groups),'temporary_audit':tmp,'large_files_20MB_count':len(large),'notes':['Do not sum nested archive members to estimate disk footprint.','Symlinks not followed; hardlinks counted once for allocated_file_bytes.','st_blocks is filesystem allocation, not guaranteed uniquely reclaimable APFS storage.','Temporary audit data are outside publication; no source deletion performed.']}
(C/'STORAGE_METRICS.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
def gb(n):return f'{n/1e9:.3f} Go'
lines=['# Stockage — mesure du 24 décembre 2026','','Les valeurs utilisent 1 Go = 10⁹ octets. Les tailles logiques additionnent les chemins de fichiers ordinaires sans suivre les liens symboliques. Les octets uniques comptent les inodes une seule fois ; les blocs alloués viennent de `st_blocks×512`. Les nombres de membres imbriqués ne doivent pas être additionnés comme un espace disque.','','## Sources et cible','','| Ensemble | Taille logique | Octets uniques par inode | Blocs de fichiers alloués |','|---|---:|---:|---:|']
for n,m in list(sources.items())+[('ARTICLE_JET_SILLAGE',final)]:lines.append(f"| {n} | {gb(m['logical_bytes'])} | {gb(m['inode_unique_bytes'])} | {gb(m['allocated_file_bytes'])} |")
lines+=['',f"Les deux sources représentent **{gb(sum(m['logical_bytes'] for m in sources.values()))} logiques**. Le seul conteneur 05_HISTORICAL_STORE représente **21,324 Go** ; il n'est pas copié dans la cible. La release canonique décompressée occupe environ 3,220 Go avant déduplication et justifie la conservation de ses contextes et de son sceau.",'',f"Le dossier final contient {final['regular_paths']:,} chemins ordinaires et {final['unique_inodes']:,} inodes de fichiers distincts. La sélection source représente {gb(sum(cats.values()))} logiques et {gb(sum(unique_cats.values()))} de contenus SHA distincts. La différence vient de copies identiques nécessaires aux chemins des kits et contextes isolés, dédupliquées par liens physiques internes.",'','## Catégories scientifiques sélectionnées','','| Catégorie | Octets logiques sélectionnés |','|---|---:|']
for c,name in [('A','ARTICLE_CORE'),('B','SUPPLEMENTARY'),('C','REPRODUCIBILITY'),('D','SCIENTIFIC_PROVENANCE')]:lines.append(f'| {c} — {name} | {cats[c]:,} ({gb(cats[c])}) |')
lines+=['','Ces catégories portent sur les fichiers sélectionnés. Les registres et documents créés par la consolidation s’ajoutent comme provenance D. Les comptes d’entrées A–G de RETENTION_MATRIX incluent conteneurs, membres et occurrences : ils ne représentent pas des copies supplémentaires.','','## Modèles, données et résultats','','| Vue sémantique | Taille logique | Taille des contenus SHA distincts |','|---|---:|---:|']
for name,ms in [('Modèles/parents/ablations (.pt/.pth/.ckpt)',sizes(model)),('Inputs scientifiques : assets, références historiques et P2, préparation P9',sizes(data))]:lines.append(f"| {name} | {gb(ms['logical'])} | {gb(ms['unique_sha'])} |")
lines+=['',f"`results/` représente **{gb(groups['results'])}** logiques ; la release `reproduction/` représente **{gb(groups['reproduction'])}**. Les modèles et données précédents sont déjà inclus dans ces dossiers : ces vues se recouvrent et ne doivent pas être additionnées. `documentation/` représente {gb(groups['documentation'])}, incluant preuves sources et registres de consolidation.",'','## Fichiers volumineux','','La liste exhaustive des fichiers d’au moins 20 Mo, avec catégorie et justification individuelle, figure dans LARGE_FILES.csv. Les quinze plus gros sont :','','| Fichier | Taille | Justification |','|---|---:|---|']
for r in large[:15]:lines.append(f"| `{r['path']}` | {gb(r['bytes'])} | {r['justification']} |")
lines+=['','Les résultats bruts P1/P2/P3 conservés permettent de vérifier certification, alias, erreurs, chronométrages et variations de replay. Les modes P2/P9/P10 permettent les futures figures sans relancer de modèle. Aucune preuve n’établissait qu’un seul tableau de synthèse suffisait à remplacer ces champs et diagnostics. Les grands tableaux d’audit garantissent la réconciliation des sources et la traçabilité des choix ; ils ne sont pas des archives historiques recopiées.','','## Espace potentiellement libérable','','Après validation de l’autonomie et de la garde distante des éléments historiques, retirer les deux sources éliminerait '+gb(sum(m['logical_bytes'] for m in sources.values()))+' de chemins logiques. La somme actuelle des blocs de fichiers des deux sources, dédupliquée par inode, est '+gb(report['source_combined_allocated_file_bytes'])+'. Cette valeur est une estimation de l’allocation observable, **pas une garantie de gain immédiat** : clones APFS, compression, snapshots et métadonnées peuvent changer la récupération réelle. La cible a ses propres inodes, sans liens physiques vers les sources.','','Aucune suppression n’a été effectuée ni autorisée par ce rapport. Les éléments G et OLD-only sans garde distante démontrée doivent rester disponibles. Le statut de consolidation du périmètre de publication n’autorise pas à supprimer l’unique copie d’un historique non résolu.','','## Espace temporaire','','Le répertoire de travail `/private/tmp/jet_sillage_audit` représente actuellement '+gb(tmp['allocated_file_bytes'])+' de blocs de fichiers ('+gb(tmp['logical_bytes'])+' logiques). Il contient la base d’inventaire et les preuves textuelles mises en cache, sans extraction intégrale des archives imbriquées. Il est extérieur à la publication et n’est requis par aucun de ses workflows ; il reste disponible pour contrôle de la construction. Aucun nettoyage définitif n’a été effectué pendant cette phase.','','Les valeurs exactes et les définitions de périmètre sont dans STORAGE_METRICS.json. Mesure prise après construction ; les tout derniers comptes rendus de validation ajoutent seulement quelques kilo-octets.']
(C/'STORAGE_REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
