# Réseau de neurones – Examen Design Pattern (GLSID)

Modélisation et implémentation Java d'un réseau de neurones artificiels avec design patterns.

| Exigence | Pattern |
|---|---|
| (a) Fonctions d'activation interchangeables | Strategy |
| (b) Ancienne fonction d'activation | Adapter |
| (c) États Construction / Training / Trained | State |
| (d) Tableau de bord | Observer |
| (e) Fonctionnalités dynamiques sur les couches | Decorator |
| (f) Journalisation | Aspect (proxy dynamique JDK) |
| (g) Sécurité | Aspect (proxy dynamique JDK) + @Secured |
| Améliorations | Builder, Factory, Template Method, Singleton, Strategy (apprentissage) |

## Exécution (JDK 11+, aucune dépendance)
```
./run.sh            # compile, lance les 30 tests puis la démonstration
```
ou manuellement :
```
javac -encoding UTF-8 -d out $(find src -name "*.java")
java -cp out ma.enset.nn.test.TestRunner
java -cp out ma.enset.nn.app.Main
```
Les diagrammes de classes (PNG) sont dans `docs/`.
