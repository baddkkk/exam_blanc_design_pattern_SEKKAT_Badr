package ma.enset.nn.aop;

import java.lang.reflect.Method;

/** Point de jonction (join point) : l'appel de méthode intercepté. */
public final class Invocation {
    @FunctionalInterface public interface Proceed { Object call() throws Throwable; }
    private final Object target; private final Method method; private final Object[] args; private final Proceed next;

    public Invocation(Object target, Method method, Object[] args, Proceed next) {
        this.target = target; this.method = method; this.args = args == null ? new Object[0] : args; this.next = next;
    }
    public Object getTarget() { return target; }
    public Method getMethod() { return method; }
    public Object[] getArgs() { return args; }
    public Object proceed() throws Throwable { return next.call(); }
    public String signature() { return target.getClass().getSimpleName() + "." + method.getName(); }
}
