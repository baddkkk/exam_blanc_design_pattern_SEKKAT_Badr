package ma.enset.nn.app;

import ma.enset.nn.aop.LoggingAspect;
import ma.enset.nn.layer.DropoutDecorator;
import ma.enset.nn.network.NeuralNetworkApi;
import ma.enset.nn.network.NeuralNetworkBuilder;
import ma.enset.nn.observer.Dashboard;
import ma.enset.nn.security.SecurityAspect;
import ma.enset.nn.security.SecurityContext;
import ma.enset.nn.security.User;
import java.util.Arrays;
import java.util.Random;

/** Démonstration : réseau 3-5-2 de la figure 11.1 avec tous les patterns et aspects actifs. */
public class Main {
    public static void main(String[] args) {
        SecurityContext sec = SecurityContext.getInstance();
        Dashboard dashboard = new Dashboard();

        NeuralNetworkApi nn = NeuralNetworkBuilder.create("Fig11.1")
                .seed(7)
                .input(3)
                .hidden(5, "sigmoid")
                .output(2, "softmax")
                .observer(dashboard)
                .withAspects(new LoggingAspect(), new SecurityAspect())   // journalisation puis sécurité
                .build();

        title("1. Appel anonyme : refusé par l'aspect de sécurité");
        try { nn.predict(new double[]{1, 0, 0}); } catch (SecurityException e) { System.out.println("   => " + e.getClass().getSimpleName()); }

        title("2. USER : predict en état Construction (State) et train (rôle insuffisant)");
        sec.login(new User("bob", "USER"));
        try { nn.predict(new double[]{1, 0, 0}); } catch (IllegalStateException e) { System.out.println("   => " + e.getMessage()); }
        try { nn.train(new double[][]{{1, 0, 0}}, new double[][]{{1, 0}}, 1, 0.1); } catch (SecurityException e) { System.out.println("   => refusé"); }

        title("3. DATA_SCIENTIST : entraînement (Construction -> Training -> Trained)");
        sec.login(new User("carol", "DATA_SCIENTIST"));
        Random r = new Random(5);
        double[][] x = new double[80][3], y = new double[80][2];
        for (int i = 0; i < 80; i++) {
            for (int k = 0; k < 3; k++) x[i][k] = r.nextDouble();
            y[i][x[i][0] > x[i][2] ? 0 : 1] = 1;         // classe 0 si x0 > x2, sinon classe 1
        }
        nn.train(x, y, 600, 0.5);

        title("4. USER : prédictions (classe 0 attendue si x0 > x2)");
        sec.login(new User("bob", "USER"));
        for (double[] in : new double[][]{{0.9, 0.5, 0.1}, {0.1, 0.5, 0.9}}) {
            double[] p = nn.predict(in);
            System.out.printf("   entrée %s -> P(classe0)=%.3f  P(classe1)=%.3f%n", Arrays.toString(in), p[0], p[1]);
        }

        title("5. Décoration dynamique de la couche cachée (Dropout 30 %)");
        sec.login(new User("carol", "DATA_SCIENTIST"));
        nn.decorateLayer(1, l -> new DropoutDecorator(l, 0.3, 99));
        double[] p = nn.predict(new double[]{0.9, 0.5, 0.1});
        System.out.printf("   sortie avec Dropout : %s%n", Arrays.toString(p));

        title("6. Tableau de bord (Observer)");
        System.out.println(dashboard.render());
        System.out.println("Transitions : " + dashboard.getTransitions());
    }
    private static void title(String t) { System.out.println("\n=== " + t); }
}
