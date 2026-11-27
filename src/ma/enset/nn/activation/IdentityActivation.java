package ma.enset.nn.activation;

/** Identité : f(x) = x. */
public class IdentityActivation implements ActivationFunction {
    public String name() { return "identity"; }
    public double activate(double x) { return x; }
    public double derivative(double x) { return 1.0; }
}
