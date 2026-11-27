package ma.enset.nn.activation;

/** ReLU : f(x) = max(0, x). */
public class ReLUActivation implements ActivationFunction {
    public String name() { return "relu"; }
    public double activate(double x) { return Math.max(0, x); }
    public double derivative(double x) { return x > 0 ? 1.0 : 0.0; }
}
