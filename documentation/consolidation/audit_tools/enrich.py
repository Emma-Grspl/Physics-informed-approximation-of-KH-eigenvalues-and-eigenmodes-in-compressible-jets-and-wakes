import pathlib,csv,json,re,collections,os
O=pathlib.Path('/Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE');C=O/'documentation/consolidation';B=pathlib.Path('/private/tmp/jet_sillage_audit')
def save(name,rs,fields=None):
 fields=fields or list(rs[0]);
 with (C/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rs)
rows=list(csv.DictReader((C/'MODEL_REGISTRY.csv').open()))
for r in rows:
 p=O/r['path'];ev=[];budgets=[];statuses=[];seeds=set();conf=[]
 for name in ['MANIFEST.json','RESULT.json','CONFIG.json','TRAINING_CONFIG.json']:
  q=p.parent/name
  if not q.is_file():continue
  try:j=json.loads(q.read_text())
  except:continue
  if not isinstance(j,dict):continue
  # Only direct or explicit record metadata; never guess seed from a directory name.
  if 'seed' in j:seeds.add(str(j['seed']))
  if isinstance(j.get('record'),dict) and 'seed' in j['record']:seeds.add(str(j['record']['seed']))
  if 'budget' in j:budgets.append(json.dumps(j['budget'],sort_keys=True))
  if 'status' in j:statuses.append(str(j['status']))
  for k in ['config','architecture','stages','initialization','n_experts','atlas','b0_kind']:
   if k in j:conf.append(k+'='+json.dumps(j[k],sort_keys=True)[:1000])
  ev.append(str(q.relative_to(O)))
 if not r['seed'] and len(seeds)==1:r['seed']=next(iter(seeds))
 if not r['model']:r['model']='NONCANONICAL_PARENT_OR_EXPERT; exact identity is SHA256'
 r['local_identity_evidence']=';'.join(ev) or r['identity_evidence'];r['budget_evidence']=' | '.join(dict.fromkeys(budgets));r['configuration_evidence']=' | '.join(conf);r['source_reported_status']=';'.join(dict.fromkeys(statuses));r['unresolved_fields']='seed' if not r['seed'] else ''
save('MODEL_REGISTRY.csv',rows)
# Reviewed roles are grounded in the saved passation and the frozen kits, not numeric labels alone.
review=[
 ('PARTIII_P0_', 'Registre des exclusions et audit du protocole avant freeze P2.', 'P0 exclusions -> P2 geometry', 'Provenance du test; registre candidat, ne pas confondre avec freeze final'),
 ('PARTIII_P1_', 'Comparaisons historiques sur coordonnées C52, baselines brutes puis pilote et full.', 'C52/C54 + 9 checkpoints -> P1 -> P4/P5/P6/P11', 'Comparaison historique complémentaire; full V3 référence de P1, pilote conservé'),
 ('PARTIII_P2_GEOMETRY_', 'Geler la nouvelle géométrie supportée et ses exclusions avant calcul des références.', 'P0/exclusions/development -> P2 geometry -> classical/direct/shooting', 'Test géométrique de publication'),
 ('PARTIII_P2_CLASSICAL_', 'Construire et certifier les références de la nouvelle géométrie P2.', 'P2 geometry + C48/C49/C51/C52 sources -> pilot/full -> reference bank', 'Référence finale full 2000; pilote préalable conservé'),
 ('PARTIII_P2_DIRECT_', 'Inférence figée des neuf modèles et initialisations nearest/IDW, puis scoring indépendant des sorties.', 'Canonical checkpoints + geometry + paired anchors -> direct -> shooting/P3/P9/P10', 'Résultat principal; échecs et diagnostics complets'),
 ('PARTIII_P2_SHOOTING_', 'Comparer initialisations et pipelines de shooting sur le test P2 figé.', 'P2 direct initializations + classical reference -> shooting -> P3/P4/P5/P6', 'Résultat principal et preuve de certification; outils review servent à exporter les preuves'),
 ('PARTIII_P2_PREP_', 'Collecter les données et preuves historiques pour préparer les exclusions et la géométrie P2.', 'historical source discovery -> preparation -> P2 geometry', 'Provenance; collecteur STORE hors workflow figé local'),
 ('PARTIII_P2_EXCEPTION_', 'Examiner les exceptions et candidats historiques de la préparation du test.', 'historical candidate inventories -> exception review -> preparation evidence', 'Provenance; archives historiques de candidats non nécessaires aux neuf modèles finaux'),
 ('PARTIII_P3_CPU_', 'Mesurer les contrats CPU figés et le panel de shooting apparié, avec répétitions et validation de replay.', 'P2 direct/shooting + geometric panel -> P3 -> P11', 'Benchmark complémentaire; matériel/protocole et replay variation conservés'),
 ('PARTIII_P3_RECOVERY_', 'Documenter la récupération et les règles de validation du replay de benchmark.', 'P3 failed/reviewed task -> frozen recovery policy -> P3 FINAL', 'Diagnostic et correctif de campagne; ne pas retirer le cas sensible'),
 ('PARTIII_P4_P5_P6_', 'Rescorer les sorties figées avec seuils emboîtés, attribution des échecs et comparaison des dérivées.', 'P1/P2/P10 -> postprocessing tables', 'Supplément et diagnostics; aucune nouvelle prédiction requise'),
 ('PARTIII_P9_PREP_', 'Matérialiser les ancres appariées, affectations et coordonnées physiques de l’ablation scratch.', 'canonical paired anchor sets + architecture -> frozen P9 inputs', 'Inputs de reproduction; exclusion de la géométrie P2 et absence de labels test contrôlées dans le manifeste'),
 ('PARTIII_P9_MATCHED_', 'Comparer deux bras scratch PINN et DATA_ONLY appariés par seed, architecture et initialisation.', 'P9 prepared inputs -> 30 expert trainings -> 18000 frozen predictions and scores', 'Ablation appariée; poids last-step et échecs conservés'),
 ('PARTIII_P10_', 'Comparer les experts forcés aux interfaces et leur accord, avec recouvrement P2 pour l’exactitude.', 'six B46/B50 checkpoints + frozen probes + P2 -> interface tables', 'Supplément; accord distinct d’exactitude et de preuve de continuité'),
 ('PARTIII_P11_', 'Auditer les budgets et coûts historiques avec couverture explicite des preuves disponibles.', 'P1/P2/P3 + 21 lineage stages + logs/accounting -> cost coverage', 'Provenance et coûts; versions conservées; coût total et amortissement non établis'),
 ('B_CANONICAL_N050_', 'Rejouer et figer la chaîne canonique B50 dans les contextes isolés propres à chaque seed.', 'strict B34 -> B42 -> local B50 -> canonical evaluation', 'Modèle canonique B50; DEVELOPMENT_NOT_BLIND'),
 ('C33_A_STRICT_', 'Construire la famille A stricte et évaluer curriculum et ablations sous budget apparié.', 'paired anchors + scratch curriculum -> canonical A27 / ablation diagnostics', 'A27 canonique; autres variantes diagnostics'),
 ('C34_B_', 'Construire, certifier et publier les ancres B densifiées appariées.', 'B42 + new classical paired anchors -> N46/N50 anchor releases', 'Inputs et provenance des budgets B46/B50'),
 ('C41_', 'Explorer et rejouer les refinements des experts B, tails, overlap et correction locale de ci.', 'B42 and densified atlas -> local candidate stages -> canonical isolated replay', 'Filiation et diagnostics; seuls les SHA canoniques font autorité'),
 ('C46_', 'Ablation canonique de budgets avec parents seed-spécifiques, replay local isolé et garde-fous.', 'strict paired budgets N42..N46 + parents -> evaluations -> canonical B46', 'Ablation et sélection traçable; N42–N44 seed34567 échecs conservés'),
 ('C47_', 'Comparer les trois familles de shooting historiques sur 36000 tentatives.', 'historical reference geometry + initializations -> raw roots/modes -> C53/C54', 'Comparaison historique complémentaire; ne remplace pas le test P2'),
 ('C48_', 'Auditer matching de pression, parité, limite neutre et convergence indépendamment du scoring.', 'provisional V55/continuity + independent matching sources -> diagnostics -> C49/C50', 'Validation classique et harmonisation'),
 ('C49_', 'Vérifier puis réparer la continuation classique, en particulier la branche A.', 'C48 audits + frozen routes -> repair2 -> C51', 'Correctif numérique documenté; version réparée et contexte préservés'),
 ('C50_', 'Auditer indépendamment des racines locales et la limite neutre.', 'cold cases + independent matching -> 46-case audit -> C51 evidence', 'Validation locale; pas de preuve globale de branche'),
 ('C51_', 'Construire une continuation enracinée sur les cibles et waypoints figés.', 'C49 repair2 + independent roots + routes -> 4042 rooted nodes -> C52', 'Construction de référence historique; 4000 cibles + 42 waypoints'),
 ('C52_', 'Générer la banque de modes natifs à partir des racines C51 figées.', 'C51 roots -> 4000 native reference modes -> C54/P1', 'Référence historique finale; distincte des références P2'),
 ('C53_', 'Certifier les shootings historiques sans lecture des labels et documenter les raffinements.', 'C47 36000 attempts -> original/original_certified/augmented -> C54', 'Certification; non-certifiés conservés dans le dénominateur'),
 ('C54_', 'Rejouer A27 scellé et appliquer le scoring final harmonisé contre C52.', 'canonical models + C52 + C53 -> harmonized pointwise/summary', 'Scoring historique définitif; remplace le critère provisoire V55 pour ce périmètre')]
rs=list(csv.DictReader((C/'CAMPAIGN_REGISTRY.csv').open()))
for r in rs:
 matched=next((v for v in review if r['campaign'].startswith(v[0])),None)
 r['reviewed_objective']=matched[1] if matched else 'NOT_INDIVIDUALLY_ESTABLISHED; consult objective_evidence and source records'
 r['reviewed_relations']=matched[2] if matched else 'See passation and chronology; no automatic replacement inferred'
 r['reviewed_publication_role']=matched[3] if matched else ('Historical evidence or sealed context only; not promoted to final result' if r.get('retained_entries') not in ('','0') else 'Outside retained workflows or unresolved history')
 r['review_basis']='documentation/scientific_protocol/SCIENTIFIC_CHRONOLOGY.md; frozen protocol/manifest file IDs in this row' if matched else 'Parsed explicit source evidence only'
 if matched and r['objective_evidence'].startswith('UNRESOLVED'):r['objective_evidence']=matched[1]+' [reviewed synthesis; evidence in review_basis]'
 if r['campaign'].startswith(('C33_A_STRICT_CURRICULUM_V2','B_CANONICAL_N050_REPLAY','C46_B_CANONICAL_BUDGET_ABLATION_V1')) and r['seeds']=='UNRESOLVED':
  r['seeds']='12345;23456;34567' if r['campaign'].startswith('C33') else '12345;34567;54321'
save('CAMPAIGN_REGISTRY.csv',rs)
# Add explicit campaign and archive names; IDs still encode the full nested chain.
src={r['source_id']:r for r in csv.DictReader((C/'SOURCE_REGISTRY.csv').open())}
def chain(sid):
 out=[]
 while sid not in ('NEW','OLD',''):
  r=src[sid];out.append(r['path']);sid=r['parent_source_id']
 return list(reversed(out))
p=C/'HISTORICAL_REMOTE_ARCHIVE_INDEX.csv';tmp=C/'HISTORICAL_REMOTE_ARCHIVE_INDEX.tmp'
with p.open() as fi,tmp.open('w',newline='') as fo:
 reader=csv.DictReader(fi);w=csv.DictWriter(fo,fieldnames=reader.fieldnames+['campaign_names','archive_name']);w.writeheader()
 for r in reader:
  ancestry=chain(r['source_id']);parts='/'.join(ancestry+[r['internal_path']]).split('/')
  names=[x for x in parts if re.match(r'^(?:PARTIII_|PartIII_|C\d{1,2}[A-Za-z]?_|B_CANONICAL_)',x) and not x.endswith(('.zip','.tar','.gz','.npz'))]
  r['campaign_names']=';'.join(dict.fromkeys(names[-2:]))
  ar=[x for x in ancestry if x.endswith(('.tar','.tar.gz','.tgz','.zip'))]
  r['archive_name']=pathlib.PurePosixPath(ar[-1]).name if ar else ''
  w.writerow(r)
os.replace(tmp,p)
print('Registries enriched:',len(rows),'model occurrences;',sum(not r['reviewed_objective'].startswith('NOT_') for r in rs),'campaign roles reviewed.')
