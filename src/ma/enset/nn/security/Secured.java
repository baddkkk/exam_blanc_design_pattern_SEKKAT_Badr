package ma.enset.nn.security;

import java.lang.annotation.*;

/** Annotation déclarative : rôles autorisés à appeler la méthode (lue par SecurityAspect). */
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.METHOD)
public @interface Secured { String[] roles(); }
