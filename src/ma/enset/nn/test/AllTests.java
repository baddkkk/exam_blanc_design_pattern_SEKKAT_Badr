package ma.enset.nn.test;

import static ma.enset.nn.test.Assert.*;

import ma.enset.nn.activation.*;
import ma.enset.nn.aop.LoggingAspect;
import ma.enset.nn.core.Connection;
import ma.enset.nn.core.Neuron;
import ma.enset.nn.layer.*;
import ma.enset.nn.logging.AppLogger;
import ma.enset.nn.network.NeuralNetworkApi;
import ma.enset.nn.network.NeuralNetworkBuilder;
import ma.enset.nn.observer.Dashboard;
import ma.enset.nn.observer.NetworkObserver;
import ma.enset.nn.security.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/** Tests unitaires et d'intégration, regroupés par exigence (a) à (g) de l'énoncé. */
public class AllTests {

    // ---------- utilitaires ----------
    private NeuralNetworkApi plain() {
        return NeuralNetworkBuilder.create("fig11.1").seed(7).input(3).hidden(5, "sigmoid").output(2, "softmax").build();
    }
    private NeuralNetworkApi secured(NetworkObserver... obs) {
        NeuralNetworkBuilder b = NeuralNetworkBuilder.create("secured").seed(7)
                .input(3).hidden(5, "sigmoid").output(2, "softmax")
                .withAspects(new LoggingAspect(), new SecurityAspect());
        for (NetworkObserver o : obs) b.observer(o);
        return b.build();
    }
    private static double sum(double[] a) { double s = 0; for (double v : a) s += v; return s; }
    private static final double[][] XOR_X = {{0,0},{0,1},{1,0},{1,1}};
    private static final double[][] XOR_Y = {{0},{1},{1},{0}};
    private double[][][] classificationData(int n) {
        Random r = new Random(5); double[][] x = new double[n][3], y = new double[n][2];
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) x[i][k] = r.nextDouble();
            y[i][x[i][0] > x[i][2] ? 0 : 1] = 1.0;
        }
        return new double[][][]{x, y};
    }

    // ---------- (a) Strategy : fonctions d'activation ----------
    @Test("Sigmoide, Identity, ReLU : valeurs de référence")
    public void a1_activationValues() {
        assertEquals(0.5, new SigmoidActivation().activate(0), 1e-12, "sigmoid(0)");
        assertEquals(1.0 / (1 + Math.exp(-2)), new SigmoidActivation().activate(2), 1e-12, "sigmoid(2)");
        assertEquals(-3.2, new IdentityActivation().activate(-3.2), 1e-12, "identity");
        assertEquals(0.0, new ReLUActivation().activate(-1), 1e-12, "relu(-1)");
        assertEquals(4.0, new ReLUActivation().activate(4), 1e-12, "relu(4)");
    }
    @Test("SoftMax : somme = 1, ordre conservé, stable pour grandes valeurs")
    public void a2_softmax() {
        double[] r = new SoftMaxActivation().activateAll(new double[]{1, 2, 3});
        assertEquals(1.0, sum(r), 1e-12, "somme");
        assertTrue(r[2] > r[1] && r[1] > r[0], "ordre");
        double[] big = new SoftMaxActivation().activateAll(new double[]{1000, 1001});
        assertTrue(!Double.isNaN(big[0]) && Math.abs(sum(big) - 1) < 1e-12, "stabilité numérique");
    }
    @Test("Les fonctions sont interchangeables à l'exécution dans un neurone")
    public void a3_interchangeable() {
        Neuron n = new Neuron("x", 0, 0, new IdentityActivation());
        assertEquals(-2.0, n.activate(-2), 1e-12, "identity");
        n.setActivation(new ReLUActivation());
        assertEquals(0.0, n.activate(-2), 1e-12, "relu après remplacement");
    }
    @Test("ActivationFactory : création par nom, nom inconnu rejeté, extension par register()")
    public void a4_factory() {
        assertEquals("sigmoid", ActivationFactory.create("SIGMOID").name(), "nom");
        assertThrows(IllegalArgumentException.class, () -> ActivationFactory.create("zzz"), "inconnue");
        ActivationFactory.register("double", () -> new ActivationFunction() {
            public String name() { return "double"; } public double activate(double x) { return 2 * x; }
            public double derivative(double x) { return 2; } });
        assertEquals(6.0, ActivationFactory.create("double").activate(3), 1e-12, "fonction enregistrée");
    }

    // ---------- (b) Adapter ----------
    @Test("Adapter : LegacyTanh utilisable comme ActivationFunction")
    public void b1_adapter() {
        ActivationFunction f = new LegacyActivationAdapter("t", new LegacyTanh());
        assertEquals(Math.tanh(0.3), f.activate(0.3), 1e-12, "valeur");
        double t = Math.tanh(0.3);
        assertEquals(1 - t * t, f.derivative(0.3), 1e-6, "dérivée numérique");
    }
    @Test("Adapter : fonction 'tanh' (legacy) utilisable dans un réseau complet")
    public void b2_adapterInNetwork() {
        assertTrue(ActivationFactory.create("tanh") instanceof LegacyActivationAdapter, "type");
        NeuralNetworkApi nn = NeuralNetworkBuilder.create("t").seed(1).input(2).hidden(3, "tanh").output(1, "identity").build();
        nn.fit();
        assertEquals(1, nn.predict(new double[]{0.2, 0.4}).length, "sortie");
    }

    // ---------- modèle : Neuron / Connection / topologie ----------
    @Test("Connexion : poids hors de [0,1] rejeté")
    public void m1_connectionWeight() {
        Neuron a = new Neuron("a", 0, 0, new IdentityActivation()), b = new Neuron("b", 0, 0, new IdentityActivation());
        assertThrows(IllegalArgumentException.class, () -> new Connection(a, b, 1.2), "poids > 1");
        assertThrows(IllegalArgumentException.class, () -> new Connection(a, b, -0.1), "poids < 0");
        assertEquals(0.4, new Connection(a, b, 0.4).getWeight(), 1e-12, "poids valide");
    }
    @Test("Neurone : S = somme(Xi*Wi) + b")
    public void m2_weightedSum() {
        Neuron s0 = new Neuron("s0", 0, 0, new IdentityActivation()), s1 = new Neuron("s1", 1, 0, new IdentityActivation());
        Neuron d = new Neuron("d", 0, 0.1, new IdentityActivation());
        d.addIncoming(new Connection(s0, d, 0.5)); d.addIncoming(new Connection(s1, d, 0.25));
        assertEquals(2.1, d.weightedSum(new double[]{2, 4}), 1e-12, "0.5*2 + 0.25*4 + 0.1");
    }
    @Test("Builder : topologie 3-5-2 de la figure 11.1 (25 connexions, poids dans [0,1])")
    public void m3_topology() {
        NeuralNetworkApi nn = plain();
        List<Layer> L = nn.getLayers();
        assertEquals(3, L.size(), "3 couches");
        assertEquals(3, L.get(0).size(), "entrée"); assertEquals(5, L.get(1).size(), "cachée"); assertEquals(2, L.get(2).size(), "sortie");
        assertEquals(LayerType.INPUT, L.get(0).getType(), "type 0"); assertEquals(LayerType.HIDDEN, L.get(1).getType(), "type 1");
        assertEquals(LayerType.OUTPUT, L.get(2).getType(), "type 2");
        int connections = 0;
        for (Layer l : L) for (Neuron n : l.getNeurons()) for (Connection c : n.getIncoming()) {
            connections++; assertTrue(c.getWeight() >= 0 && c.getWeight() <= 1, "poids dans [0,1]");
        }
        assertEquals(25, connections, "3*5 + 5*2");
    }
    @Test("Builder : spécifications invalides rejetées")
    public void m4_builderValidation() {
        assertThrows(IllegalStateException.class, () -> NeuralNetworkBuilder.create("x").input(3).build(), "sans sortie");
        assertThrows(IllegalStateException.class, () -> NeuralNetworkBuilder.create("x").hidden(3, "relu").output(1, "relu").build(), "sans entrée");
    }
    @Test("Template Method : couche d'entrée refuse un vecteur de mauvaise taille")
    public void m5_inputSize() {
        NeuralNetworkApi nn = plain(); nn.fit();
        assertThrows(IllegalArgumentException.class, () -> nn.predict(new double[]{1, 2}), "taille");
    }

    // ---------- (c) State ----------
    @Test("State : predict interdit en Construction, fit() -> Trained puis predict OK")
    public void c1_fitAndPredict() {
        NeuralNetworkApi nn = plain();
        assertEquals("Construction", nn.getStateName(), "état initial");
        assertThrows(IllegalStateException.class, () -> nn.predict(new double[]{1, 0, 1}), "predict en Construction");
        nn.fit();
        assertEquals("Trained", nn.getStateName(), "après fit");
        double[] out = nn.predict(new double[]{1, 0, 1});
        assertEquals(1.0, sum(out), 1e-9, "sortie SoftMax");
    }
    @Test("State : train() Construction -> Training -> Trained (séquence observée)")
    public void c2_trainTransitions() {
        Dashboard d = new Dashboard();
        NeuralNetworkApi nn = NeuralNetworkBuilder.create("n").seed(3).input(3).hidden(4, "sigmoid").output(2, "softmax").observer(d).build();
        double[][][] data = classificationData(20);
        nn.train(data[0], data[1], 20, 0.3);
        assertEquals(List.of("Construction -> Training", "Training -> Trained"), d.getTransitions(), "transitions");
        assertEquals("Trained", nn.getStateName(), "état final");
    }
    @Test("State : predict/fit/train interdits pendant l'état Training")
    public void c3_forbiddenDuringTraining() {
        NeuralNetworkApi[] holder = new NeuralNetworkApi[1];
        List<String> seen = new ArrayList<>();
        NetworkObserver spy = new NetworkObserver() {
            public void onStateChanged(String n, String o, String s) {}
            public void onTrainingProgress(String n, int e, int t, double l) {
                for (Runnable r : new Runnable[]{ () -> holder[0].predict(new double[]{0, 0, 0}), () -> holder[0].fit(),
                        () -> holder[0].train(new double[][]{{0, 0, 0}}, new double[][]{{1, 0}}, 1, 0.1)})
                    try { r.run(); seen.add("AUCUNE"); } catch (IllegalStateException ex) { seen.add("ISE"); }
            }
        };
        holder[0] = NeuralNetworkBuilder.create("n").seed(3).input(3).hidden(4, "sigmoid").output(2, "softmax").observer(spy).build();
        double[][][] data = classificationData(10);
        holder[0].train(data[0], data[1], 10, 0.3);
        assertTrue(!seen.isEmpty() && seen.stream().allMatch("ISE"::equals), "toutes les opérations refusées : " + seen);
    }
    @Test("State : fit() deux fois et ré-entraînement (Trained -> Training -> Trained)")
    public void c4_fitTwiceAndRetrain() {
        Dashboard d = new Dashboard();
        NeuralNetworkApi nn = NeuralNetworkBuilder.create("n").seed(3).input(3).hidden(4, "sigmoid").output(2, "softmax").observer(d).build();
        nn.fit();
        assertThrows(IllegalStateException.class, nn::fit, "fit() en Trained");
        double[][][] data = classificationData(10);
        nn.train(data[0], data[1], 5, 0.1);
        assertEquals(List.of("Construction -> Trained", "Trained -> Training", "Training -> Trained"), d.getTransitions(), "séquence");
    }
    @Test("State : données incohérentes -> exception, l'état reste Construction")
    public void c5_invalidTrainingData() {
        NeuralNetworkApi nn = plain();
        assertThrows(IllegalArgumentException.class, () -> nn.train(new double[][]{{1, 2}}, new double[][]{{1, 0}}, 5, 0.1), "dimensions");
        assertEquals("Construction", nn.getStateName(), "état inchangé");
    }

    // ---------- apprentissage ----------
    @Test("Apprentissage : XOR (2-6-1 sigmoïde) appris par rétropropagation")
    public void t1_xor() {
        NeuralNetworkApi nn = NeuralNetworkBuilder.create("xor").seed(11).input(2).hidden(6, "sigmoid").output(1, "sigmoid").build();
        nn.train(XOR_X, XOR_Y, 12000, 0.8);
        for (int i = 0; i < 4; i++) {
            double p = nn.predict(XOR_X[i])[0];
            assertTrue(Math.abs(p - XOR_Y[i][0]) < 0.2, "XOR " + java.util.Arrays.toString(XOR_X[i]) + " -> " + p);
        }
    }
    @Test("Apprentissage : classification 3-5-2 SoftMax, perte décroissante, précision >= 90 %")
    public void t2_classification() {
        List<Double> losses = new ArrayList<>();
        NetworkObserver rec = new NetworkObserver() {
            public void onStateChanged(String n, String o, String s) {}
            public void onTrainingProgress(String n, int e, int t, double l) { losses.add(l); }
        };
        NeuralNetworkApi nn = NeuralNetworkBuilder.create("c").seed(7).input(3).hidden(5, "sigmoid").output(2, "softmax").observer(rec).build();
        double[][][] d = classificationData(80);
        nn.train(d[0], d[1], 600, 0.5);
        assertTrue(losses.get(losses.size() - 1) < losses.get(0), "perte décroissante : " + losses);
        int ok = 0;
        for (int i = 0; i < 80; i++) { double[] p = nn.predict(d[0][i]); if ((p[0] > p[1] ? 0 : 1) == (d[1][i][0] == 1 ? 0 : 1)) ok++; }
        assertTrue(ok >= 72, "précision " + ok + "/80");
    }

    // ---------- (d) Observer ----------
    @Test("Observer : plusieurs observateurs, retrait, compteur de prédictions")
    public void d1_observers() {
        Dashboard d1 = new Dashboard(), d2 = new Dashboard();
        NeuralNetworkApi nn = plain();
        nn.addObserver(d1); nn.addObserver(d2);
        nn.fit();
        assertEquals("Trained", d1.getCurrentState(), "d1"); assertEquals("Trained", d2.getCurrentState(), "d2");
        nn.removeObserver(d2);
        nn.predict(new double[]{1, 1, 1}); nn.predict(new double[]{0, 1, 0});
        assertEquals(2, d1.getPredictionCount(), "d1 notifié"); assertEquals(0, d2.getPredictionCount(), "d2 retiré");
    }
    @Test("Observer : le tableau de bord reçoit la progression et la perte")
    public void d2_dashboardProgress() {
        Dashboard d = new Dashboard();
        NeuralNetworkApi nn = NeuralNetworkBuilder.create("n").seed(3).input(3).hidden(4, "sigmoid").output(2, "softmax").observer(d).build();
        double[][][] data = classificationData(20);
        nn.train(data[0], data[1], 100, 0.3);
        assertEquals(10, d.getProgressEvents(), "10 notifications de progression");
        assertTrue(d.getLastLoss() > 0, "perte renseignée");
        assertTrue(d.render().contains("Trained"), "rendu");
    }

    // ---------- (e) Decorator ----------
    private InputLayer rawLayer() {
        List<Neuron> ns = new ArrayList<>();
        for (int i = 0; i < 3; i++) ns.add(new Neuron("i" + i, i, 0, new IdentityActivation()));
        return new InputLayer("raw", ns);
    }
    @Test("Decorator : normalisation L2, clipping, dropout (actif / désactivé)")
    public void e1_decorators() {
        double[] in = {3, 4, 0};
        assertEquals(0.6, new L2NormalizationDecorator(rawLayer()).forward(in)[0], 1e-12, "L2");
        double[] clip = new ClippingDecorator(rawLayer(), 0, 3.5).forward(in);
        assertEquals(3.0, clip[0], 1e-12, "clip bas inchangé"); assertEquals(3.5, clip[1], 1e-12, "clip haut");
        DropoutDecorator dr = new DropoutDecorator(rawLayer(), 0.5, 7);
        double[] o = dr.forward(new double[]{1, 1, 1});
        for (double v : o) assertTrue(v == 0.0 || Math.abs(v - 2.0) < 1e-12, "0 ou rééchelonné x2 : " + v);
        dr.setActive(false);
        assertEquals(1.0, dr.forward(new double[]{1, 1, 1})[2], 1e-12, "dropout désactivé");
    }
    @Test("Decorator : empilement (Clipping(L2(couche))) et délégation au noyau")
    public void e2_stacking() {
        Layer stacked = new ClippingDecorator(new L2NormalizationDecorator(rawLayer()), 0, 0.7);
        double[] o = stacked.forward(new double[]{3, 4, 0});
        assertEquals(0.6, o[0], 1e-12, "0.6"); assertEquals(0.7, o[1], 1e-12, "0.8 coupé à 0.7");
        assertEquals("raw", stacked.getName(), "délégation getName");
        assertTrue(stacked.unwrap() instanceof InputLayer, "unwrap = noyau");
    }
    @Test("Decorator : ajout DYNAMIQUE sur un réseau déjà construit modifie predict()")
    public void e3_dynamicDecoration() {
        NeuralNetworkApi nn = plain(); nn.fit();
        double[] before = nn.predict(new double[]{1, 0, 0});
        assertTrue(before[0] > 0.5 || before[1] > 0.5, "une sortie > 0.5 (somme = 1)");
        nn.decorateLayer(2, l -> new ClippingDecorator(l, 0, 0.5));
        double[] after = nn.predict(new double[]{1, 0, 0});
        for (double v : after) assertTrue(v <= 0.5 + 1e-12, "sortie bornée à 0.5 : " + v);
        assertEquals(3, nn.getLayers().size(), "nombre de couches inchangé");
    }
    @Test("Decorator : l'apprentissage n'est pas perturbé par les décorateurs")
    public void e4_trainingIgnoresDecorators() {
        NeuralNetworkApi nn = NeuralNetworkBuilder.create("d").seed(7).input(3)
                .hidden(5, "sigmoid").decorate(l -> new DropoutDecorator(l, 0.5, 1))
                .output(2, "softmax").build();
        double[][][] d = classificationData(40);
        nn.train(d[0], d[1], 300, 0.5);
        assertEquals("Trained", nn.getStateName(), "entraîné malgré le dropout");
    }

    // ---------- (f) Aspect de journalisation ----------
    @Test("Aspect logging : appels du réseau ET des couches journalisés (entrée/sortie/durée)")
    public void f1_logging() {
        SecurityContext.getInstance().login(new User("alice", "ADMIN"));
        NeuralNetworkApi nn = secured();
        nn.fit(); nn.predict(new double[]{1, 0, 1});
        String log = String.join("\n", AppLogger.getInstance().getEntries());
        for (String expected : new String[]{"-> NeuralNetwork.fit", "<- NeuralNetwork.fit", "-> NeuralNetwork.predict([1.0, 0.0, 1.0])",
                "-> InputLayer.forward", "-> HiddenLayer.forward", "-> OutputLayer.forward", " us]"})
            assertTrue(log.contains(expected), "journal manquant : " + expected);
    }
    @Test("Aspect logging : les exceptions sont journalisées puis propagées")
    public void f2_loggingExceptions() {
        SecurityContext.getInstance().login(new User("alice", "ADMIN"));
        NeuralNetworkApi nn = secured();
        assertThrows(IllegalStateException.class, () -> nn.predict(new double[]{1, 0, 1}), "propagation");
        assertTrue(String.join("\n", AppLogger.getInstance().getEntries()).contains("!! NeuralNetwork.predict a levé IllegalStateException"), "trace d'erreur");
    }

    // ---------- (g) Aspect de sécurité ----------
    @Test("Aspect sécurité : utilisateur non authentifié refusé")
    public void g1_unauthenticated() {
        NeuralNetworkApi nn = secured();
        assertThrows(AccessDeniedException.class, () -> nn.predict(new double[]{1, 0, 1}), "anonyme");
        assertThrows(AccessDeniedException.class, nn::getStateName, "même un getter");
    }
    @Test("Aspect sécurité : rôle USER peut prédire mais ni entraîner ni fit ni décorer")
    public void g2_roleUser() {
        NeuralNetworkApi admin = secured();
        SecurityContext.getInstance().login(new User("admin", "ADMIN")); admin.fit();
        SecurityContext.getInstance().login(new User("bob", "USER"));
        assertEquals(1.0, sum(admin.predict(new double[]{1, 0, 1})), 1e-9, "USER peut prédire");
        assertThrows(AccessDeniedException.class, admin::fit, "USER ne peut pas fit");
        assertThrows(AccessDeniedException.class, () -> admin.train(new double[][]{{1, 0, 1}}, new double[][]{{1, 0}}, 1, 0.1), "USER ne peut pas train");
        assertThrows(AccessDeniedException.class, () -> admin.decorateLayer(1, l -> l), "USER ne peut pas décorer");
        assertEquals("Trained", admin.getStateName(), "état inchangé");
    }
    @Test("Aspect sécurité : DATA_SCIENTIST peut entraîner ; refus tracés dans l'audit")
    public void g3_roleScientistAndAudit() {
        NeuralNetworkApi nn = secured();
        SecurityContext.getInstance().login(new User("eve", "USER"));
        assertThrows(AccessDeniedException.class, nn::fit, "refus");
        SecurityContext.getInstance().login(new User("carol", "DATA_SCIENTIST"));
        double[][][] d = classificationData(10);
        nn.train(d[0], d[1], 5, 0.1);
        assertEquals("Trained", nn.getStateName(), "entraînement autorisé");
        assertTrue(String.join("\n", AppLogger.getInstance().getEntries()).contains("SECURITE accès refusé à NeuralNetwork.fit pour eve"), "audit");
    }

    // ---------- Singleton ----------
    @Test("Singleton : AppLogger et SecurityContext n'ont qu'une instance")
    public void s1_singleton() {
        assertTrue(AppLogger.getInstance() == AppLogger.getInstance(), "AppLogger");
        assertTrue(SecurityContext.getInstance() == SecurityContext.getInstance(), "SecurityContext");
    }
}
