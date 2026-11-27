package ma.enset.nn.test;

import java.lang.reflect.Method;

public final class TestRunner {
    public static void main(String[] args) throws Exception {
        ma.enset.nn.logging.AppLogger.getInstance().setEcho(false);
        int pass = 0, fail = 0;
        Class<?> cls = AllTests.class;
        for (Method m : cls.getDeclaredMethods()) {
            Test t = m.getAnnotation(Test.class);
            if (t == null) continue;
        }
        java.util.List<Method> methods = new java.util.ArrayList<>();
        for (Method m : cls.getDeclaredMethods()) if (m.isAnnotationPresent(Test.class)) methods.add(m);
        methods.sort(java.util.Comparator.comparing(Method::getName));
        for (Method m : methods) {
            Object inst = cls.getDeclaredConstructor().newInstance();
            ma.enset.nn.security.SecurityContext.getInstance().logout();
            ma.enset.nn.logging.AppLogger.getInstance().clear();
            String label = m.getAnnotation(Test.class).value();
            try { m.invoke(inst); pass++; System.out.printf("  [PASS] %-34s %s%n", m.getName(), label); }
            catch (java.lang.reflect.InvocationTargetException e) {
                fail++; System.out.printf("  [FAIL] %-34s %s%n         -> %s%n", m.getName(), label, e.getCause());
            }
        }
        System.out.printf("%nRésultat : %d tests, %d réussis, %d échecs%n", pass + fail, pass, fail);
        System.exit(fail == 0 ? 0 : 1);
    }
}
