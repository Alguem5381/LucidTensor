using LucidTensor.Core;
using LucidTensor.UI.Playback.Explanation;

namespace LucidTensor.UI.Playback.Operations;

internal static class ActivationAndLossCatalog
{
    public static void Register(OperationCatalog catalog)
    {
        catalog.Register(new UnaryPresentation("Relu", "ReLU", "ReLU",
            (value, _) => $@"\max(0,{value})", context => $@"\mathbf{{1}}_{{{context.A}>0}}"));
        catalog.Register(new UnaryPresentation("LeakyRelu", "Leaky ReLU", "LReLU",
            (value, options) => $@"\max(0,{value})+{Number(options.NegativeSlope)}\min(0,{value})",
            context => $@"\begin{{cases}}1&{context.A}>0\\{Number(context.Options.NegativeSlope)}&{context.A}\leq0\end{{cases}}"));
        catalog.Register(new UnaryPresentation("Sigmoid", "Sigmoid", "σ",
            (value, _) => $@"\frac{{1}}{{1+e^{{-({value})}}}}", context => $@"{context.Output}(1-{context.Output})"));
        catalog.Register(new UnaryPresentation("Tanh", "Tanh", "tanh",
            (value, _) => $@"\tanh\left({value}\right)", context => $"1-{context.Output}^2"));
        catalog.Register(new UnaryPresentation("Abs", "Valor absoluto", "|x|",
            (value, _) => $@"\left|{value}\right|", context => $@"\operatorname{{sign}}({context.A})"));
        catalog.Register(new UnaryPresentation("Exp", "Exponencial", "exp",
            (value, _) => $@"e^{{{value}}}", context => context.Output));
        catalog.Register(new UnaryPresentation("Log", "Logaritmo natural", "ln",
            (value, _) => $@"\ln\left({value}\right)", context => $@"\frac{{1}}{{{context.A}}}"));
        catalog.Register(new UnaryPresentation("Sqrt", "Raiz quadrada", "√",
            (value, _) => $@"\sqrt{{{value}}}", context => $@"\frac{{1}}{{2{context.Output}}}"));
        catalog.Register(new UnaryPresentation("Sign", "Sinal", "sgn",
            (value, _) => $@"\operatorname{{sign}}\left({value}\right)"));
        catalog.Register(new UnaryPresentation("ReluSlope", "Derivada local da ReLU", "ReLU′",
            (value, _) => $@"\mathbf{{1}}_{{{value}>0}}"));
        catalog.Register(new UnaryPresentation("LeakyReluSlope", "Derivada local da Leaky ReLU", "LReLU′",
            (value, options) => $@"\begin{{cases}}1&{value}>0\\{Number(options.NegativeSlope)}&{value}\leq0\end{{cases}}"));
        catalog.Register(new UnaryPresentation("SigmoidSlope", "Derivada local da sigmoid", "σ′",
            (value, _) => $@"\frac{{e^{{-|{value}|}}}}{{(1+e^{{-|{value}|}})^2}}"));
        catalog.Register(new UnaryPresentation("TanhSlope", "Derivada local da tanh", "tanh′",
            (value, _) => $@"\frac{{4e^{{-2|{value}|}}}}{{(1+e^{{-2|{value}|}})^2}}"));
        catalog.Register(new SoftmaxPresentation());
        catalog.Register(new LossPresentation("SoftmaxGradient", "Gradiente do Softmax",
            (values, _, count) => $@"{values[1]}\odot\left({values[0]}-\operatorname{{sum}}_k({values[0]}\odot {values[1]})\right)"));
        catalog.Register(new LossPresentation("HuberLoss", "Erro de Huber",
            (values, options, count) => $@"\operatorname{{mean}}\left(\operatorname{{Huber}}_{{{Number(options.Delta)}}}({values[0]}-{values[1]})\right)",
            context => $@"\frac{{\operatorname{{clip}}(\left({context.A}\right)_i-\left({context.B}\right)_i,-{Number(context.Options.Delta)},{Number(context.Options.Delta)})}}{{{context.Elements}}}"));
        catalog.Register(new LossPresentation("HuberGradient", "Derivada local de Huber",
            (values, options, count) => $@"\frac{{\operatorname{{clip}}({values[0]}-{values[1]},-{Number(options.Delta)},{Number(options.Delta)})}}{{{count}}}",
            elementwise: true));
        catalog.Register(new LossPresentation("BinaryCrossEntropy", "Entropia cruzada binária",
            (values, _, count) => $@"\operatorname{{mean}}\left(\max({values[0]},0)-{values[0]}\odot {values[1]}+\ln(1+e^{{-|{values[0]}|}})\right)",
            context => $@"\frac{{\sigma(\left({context.A}\right)_i)-\left({context.B}\right)_i}}{{{context.Elements}}}"));
        catalog.Register(new LossPresentation("BinaryCrossEntropyGradient", "Derivada local da entropia binária",
            (values, _, count) => $@"\frac{{\sigma({values[0]})-{values[1]}}}{{{count}}}", elementwise: true));
        catalog.Register(new LossPresentation("CrossEntropy", "Entropia cruzada multiclasse",
            (values, options, count) => $@"-\operatorname{{mean}}\left(\operatorname{{sum}}_{{{options.Axis}}}({values[1]}\odot\operatorname{{logsoftmax}}_{{{options.Axis}}}({values[0]}))\right)",
            context => $@"\frac{{\operatorname{{softmax}}_{{{context.Options.Axis}}}({context.A})_i-\left({context.B}\right)_i}}{{{context.Groups}}}", classReduction: true));
        catalog.Register(new LossPresentation("CrossEntropyGradient", "Derivada local da entropia multiclasse",
            (values, options, count) => $@"\frac{{\operatorname{{softmax}}_{{{options.Axis}}}({values[0]})-{values[1]}}}{{{count}}}", classReduction: true));
        catalog.Register(new LossPresentation("CrossEntropyTargetGradient", "Derivada em relação ao alvo",
            (values, options, count) => $@"-\frac{{\operatorname{{logsoftmax}}_{{{options.Axis}}}({values[0]})}}{{{count}}}", classReduction: true));
    }

    private static string Number(float value) => MathNotation.Number(value);
}
