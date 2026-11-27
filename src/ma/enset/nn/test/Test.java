package ma.enset.nn.test;

import java.lang.annotation.*;

/** Mini-framework de test (équivalent allégé de @Test de JUnit, sans dépendance externe). */
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.METHOD)
public @interface Test { String value() default ""; }
