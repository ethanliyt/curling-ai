using System;
using System.Collections.Generic;
using System.Reflection;

namespace CurlingBridge
{
    /// <summary>Cached reflection access to the game's private members.</summary>
    internal static class Refl
    {
        private const BindingFlags All =
            BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;

        private static readonly Dictionary<string, FieldInfo> Fields = new Dictionary<string, FieldInfo>();
        private static readonly Dictionary<string, MethodInfo> Methods = new Dictionary<string, MethodInfo>();

        public static FieldInfo Field(Type type, string name)
        {
            string key = type.FullName + "::" + name;
            if (Fields.TryGetValue(key, out var f)) return f;
            for (var t = type; t != null && f == null; t = t.BaseType) f = t.GetField(name, All);
            if (f == null) throw new MissingFieldException(type.Name, name);
            Fields[key] = f;
            return f;
        }

        public static T Get<T>(object obj, string name) => (T)Field(obj.GetType(), name).GetValue(obj);

        public static void Set(object obj, string name, object value) => Field(obj.GetType(), name).SetValue(obj, value);

        /// <summary>Invoke a (parameterless unless args given) method by name; assumes no overloads.</summary>
        public static object Call(object obj, string name, params object[] args)
        {
            var type = obj.GetType();
            string key = type.FullName + "::" + name + "/" + args.Length;
            if (!Methods.TryGetValue(key, out var m))
            {
                foreach (var cand in type.GetMethods(All))
                {
                    if (cand.Name == name && cand.GetParameters().Length == args.Length) { m = cand; break; }
                }
                if (m == null) throw new MissingMethodException(type.Name, name);
                Methods[key] = m;
            }
            return m.Invoke(obj, args);
        }
    }
}
