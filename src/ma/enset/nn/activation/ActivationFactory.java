package ma.enset.nn.activation;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Supplier;

/**
 * PATTERN FACTORY (registre) : crée les fonctions d'activation à partir de leur nom.
 * Ouvert à l'extension : register() permet d'ajouter une fonction sans modifier le code existant.
 */
public final class ActivationFactory {
    private static final Map<String, Supplier<ActivationFunction>> REGISTRY = new ConcurrentHashMap<>();
    static {
        register("sigmoid", SigmoidActivation::new);
        register("identity", IdentityActivation::new);
        register("softmax", SoftMaxActivation::new);
        register("relu", ReLUActivation::new);
        register("tanh", () -> new LegacyActivationAdapter("tanh", new LegacyTanh())); // via l'Adapter
    }
    private ActivationFactory() {}

    public static void register(String name, Supplier<ActivationFunction> s) { REGISTRY.put(name.toLowerCase(), s); }

    public static ActivationFunction create(String name) {
        Supplier<ActivationFunction> s = REGISTRY.get(name.toLowerCase());
        if (s == null) throw new IllegalArgumentException("Fonction d'activation inconnue : " + name);
        return s.get();
    }
}
