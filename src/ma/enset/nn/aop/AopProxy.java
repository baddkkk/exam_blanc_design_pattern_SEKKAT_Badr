package ma.enset.nn.aop;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;

/**
 * PATTERN PROXY (proxy dynamique JDK) + CHAIN OF RESPONSIBILITY : tissage d'aspects sans AspectJ.
 * Les aspects sont chaînés dans l'ordre : le premier est le plus externe.
 */
public final class AopProxy {
    private AopProxy() {}

    @SuppressWarnings("unchecked")
    public static <T> T wrap(T target, Class<T> iface, Aspect... aspects) {
        return (T) Proxy.newProxyInstance(iface.getClassLoader(), new Class<?>[]{iface},
                (proxy, method, args) -> {
                    if (method.getDeclaringClass() == Object.class) return invokeTarget(target, method, args);
                    return chain(0, target, method, args, aspects);
                });
    }

    private static Object chain(int i, Object target, Method m, Object[] args, Aspect[] aspects) throws Throwable {
        if (i == aspects.length) return invokeTarget(target, m, args);
        return aspects[i].around(new Invocation(target, m, args, () -> chain(i + 1, target, m, args, aspects)));
    }

    private static Object invokeTarget(Object target, Method m, Object[] args) throws Throwable {
        try { return m.invoke(target, args); }
        catch (InvocationTargetException e) { throw e.getCause(); }
    }
}
