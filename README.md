# LucidTensor

O LucidTensor permite construir redes neurais, treinar com dados de arquivos CSV ou JSON e acompanhar os cálculos da retropropagação. A visualização relaciona as operações da rede, suas derivadas e a atualização dos parâmetros.

## Executar a versão desktop

### Requisitos

- [SDK do .NET 10](https://dotnet.microsoft.com/pt-br/download/dotnet/10.0), incluindo as ferramentas de compilação.
- Git para baixar o repositório.
- Acesso à internet para restaurar as dependências e carregar o exemplo Iris.

Confira a instalação do SDK:

```sh
dotnet --version
```

A versão deve começar com `10.`. Se o comando não for encontrado, instale o SDK e abra novamente o terminal.

### Baixar e abrir

```sh
git clone --branch main --single-branch https://github.com/Alguem5381/LucidTensor.git
cd LucidTensor
dotnet restore hosts/LucidTensor.UI.Desktop/LucidTensor.UI.Desktop.csproj
dotnet run --project hosts/LucidTensor.UI.Desktop/LucidTensor.UI.Desktop.csproj -c Release
```

Os comandos devem ser executados na pasta do repositório. Execute o projeto desktop indicado, pois a solução também contém projetos para outras plataformas, com requisitos próprios.

A primeira execução pode demorar para baixar as dependências e compilar. Não é necessário instalar modelos de projeto do Avalonia nem uma IDE para usar esses comandos.

## Primeiro exemplo: classificar flores Iris

1. Abra o menu de navegação no canto superior esquerdo e escolha **Construção**.
2. Abra as ferramentas pelo botão no canto superior direito, caso estejam recolhidas.
3. Na aba **Dados**, clique em **Abrir exemplo Iris** e aguarde a confirmação de que o exemplo está pronto.
4. Recolha as ferramentas para explorar a rede. O exemplo já configura os dados, as entradas, a saída, os parâmetros, a função de erro e o otimizador.
5. No menu de navegação, escolha **Treinamento** e clique em **Treinar**.
6. Alterne a métrica entre **Erro** e **Acurácia** para acompanhar as curvas de treino e validação.
7. Ao terminar, clique em **Avaliar teste** e abra **Resultados** para consultar as classes esperadas e previstas.

O exemplo recebe quatro medidas de cada flor e prevê uma entre três espécies: setosa, versicolor e virginica. A rede possui oito unidades na camada oculta, ativação Tanh e três valores de saída. Ela utiliza Adam com taxa de aprendizagem `0,001` e entropia cruzada multiclasse. São 100 épocas por execução do comando de treino.

As 150 amostras são divididas de forma estratificada em 90 de treino, 30 de validação e 30 de teste. Treino atualiza os parâmetros; validação acompanha o aprendizado; teste é avaliado separadamente com os parâmetros atuais. Os resultados dependem da configuração e não garantem a mesma acurácia em outros dados.

O botão **Configurações** permite alterar épocas, taxa de aprendizagem e velocidade. Para uma primeira execução, mantenha os valores do exemplo. Deixe **Guardar cálculos para reprodução** desmarcado durante treinos longos: é possível executar um novo passo diretamente na visualização da rede.

### Fonte do exemplo

O CSV é obtido de [seaborn-data: iris.csv](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv). O botão do exemplo substitui a configuração atual; depois de carregá-lo, a rede e os dados podem ser editados.

## Acompanhar a retropropagação

1. Carregue o exemplo Iris ou aplique uma rede com dados compatíveis.
2. Escolha **Rede Neural** no menu de navegação.
3. Clique no botão de seta circular, **Executar uma passagem**, para calcular e acompanhar um passo de treinamento.
4. Use **Reproduzir/Pausar** para controlar a apresentação. As setas permitem mudar a operação ou o contexto; os nomes dos comandos aparecem ao passar o cursor sobre os botões.
5. Na explicação, observe a operação original, a regra de derivação, os valores da célula em foco e o resultado. Durante a retropropagação, o **Objetivo** permite escolher qual parâmetro acompanhar.
6. Use a lupa para ajustar o zoom e arraste uma área livre para deslocar a visão. O botão de relógio altera o intervalo entre os cálculos.
7. Ao chegar ao final, **Continuar treinamento** executa outro passo com os parâmetros atualizados.

A reprodução permite acompanhar propagação, cálculo do erro, retropropagação e atualização. Executar uma passagem modifica os parâmetros: trata-se de um passo real de treinamento.

## Construir outra rede e usar outros dados

Em **Construção**, as ferramentas se organizam em cinco abas:

- **Tensores:** entradas, constantes e parâmetros treináveis, com formatos e inicializações configuráveis.
- **Operações:** cálculos tensoriais e funções de ativação para conectar os nós.
- **Nó:** configuração do elemento selecionado e de suas entradas.
- **Treino:** funções de erro e otimizador.
- **Dados:** importação local ou por URL, tratamento de campos e associação aos tensores de entrada e saída.

Depois de configurar a rede e os dados, consulte as pendências, clique em **Validar rede** e em **Aplicar rede e dados**. Uma URL deve apontar diretamente para um CSV ou JSON, não para uma página de visualização do arquivo. O programa permite mais de uma entrada e mais de uma saída, desde que seus formatos e os campos associados sejam compatíveis.

## Recursos matemáticos

- Operações: soma, subtração, produto elemento a elemento, divisão, multiplicação matricial, produto escalar, transposição, soma e média dos elementos e quadrado.
- Ativações: ReLU, Leaky ReLU, Sigmoid, Tanh e Softmax.
- Funções de erro: erro quadrático médio, erro absoluto médio, Huber e entropias cruzadas binária e multiclasse a partir de escores.
- Otimizadores: SGD, SGD com momentum e Adam.

## Organização do código

- `src/LucidTensor.Core`: tensores, diferenciação automática, construção de redes e treinamento.
- `src/LucidTensor.IO`: leitura de fontes locais e HTTP, formatos e preparação dos conjuntos de dados.
- `src/LucidTensor.UI`: construção visual, treinamento, métricas e reprodução dos cálculos.
- `hosts/LucidTensor.UI.Desktop`: ponto de entrada da versão desktop.

## Versões para navegador e Android

- [Abrir no navegador](https://alguem5381.github.io/LucidTensor/).
- [Baixar o APK Android](https://github.com/Alguem5381/LucidTensor/releases/latest/download/LucidTensor-android-arm64.apk) ou consultar todas as [releases](https://github.com/Alguem5381/LucidTensor/releases).

A versão web executa os cálculos no próprio dispositivo, sem instalar o .NET. O primeiro carregamento pode demorar, pois inclui o programa e seu ambiente de execução. Links de dados externos precisam permitir acesso pelo navegador; arquivos CSV e JSON também podem ser selecionados localmente.

O APK é destinado a celulares ARM64 com Android 6.0 ou posterior. Baixe o arquivo, abra-o no celular e, se solicitado, permita a instalação pelo navegador ou gerenciador de arquivos utilizado. As etapas do exemplo Iris e da visualização são as mesmas nas duas versões.

## Executar as outras plataformas pelo código

Execute os comandos abaixo na pasta do repositório. Cada plataforma precisa de sua própria carga de trabalho do .NET; não é necessário instalar todas para executar apenas uma versão.

### Navegador

Instale as ferramentas WebAssembly e inicie o programa:

```sh
dotnet workload install wasm-tools
dotnet run --project hosts/LucidTensor.UI.Browser/LucidTensor.UI.Browser.csproj -c Release --no-launch-profile
```

Abra o endereço HTTP indicado por **App url** no terminal. A porta é escolhida durante a execução. Para gerar os arquivos que podem ser hospedados em um servidor estático:

```sh
dotnet publish hosts/LucidTensor.UI.Browser/LucidTensor.UI.Browser.csproj -c Release -o artifacts/browser
```

O conteúdo do site fica em `artifacts/browser/wwwroot`. Para testá-lo localmente, usando Python 3:

```sh
python3 -m http.server 5236 --directory artifacts/browser/wwwroot
```

Abra [http://localhost:5236](http://localhost:5236). No Windows, o comando do Python pode ser `py -3` em vez de `python3`. Use um servidor HTTP; abrir o `index.html` diretamente não executa o programa.

### Android por USB

Além do SDK do .NET 10, instale o JDK 21 e o Android SDK, disponíveis pela configuração do Android Studio. O Android SDK precisa incluir Platform Tools, a plataforma e as ferramentas de compilação exigidas pela carga de trabalho. Confira os requisitos na [documentação do Avalonia para Android](https://docs.avaloniaui.net/docs/deployment/android).

No celular, habilite as opções de desenvolvedor e a depuração USB. Conecte-o ao computador, aceite a autorização de depuração e execute:

```sh
dotnet workload install android
adb devices
dotnet build hosts/LucidTensor.UI.Android/LucidTensor.UI.Android.csproj -c Debug -r android-arm64 -t:Install
```

O dispositivo deve aparecer com o estado `device`. Depois da instalação, abra **LucidTensor** no celular. Para um emulador x64, use `-r android-x64` no lugar de `-r android-arm64`.

Se o .NET não localizar o Android SDK ou o Java, acrescente ao comando de compilação `-p:AndroidSdkDirectory="CAMINHO_DO_ANDROID_SDK"` e `-p:JavaSdkDirectory="CAMINHO_DO_JDK_21"`, substituindo os caminhos pelos locais de instalação. Para testar por USB, use a compilação `Debug`; o APK das releases possui assinatura própria.

### iOS

O repositório também contém um host iOS, que ainda não foi validado neste projeto. Ele exige macOS, Xcode e a carga de trabalho `ios`. Em um Mac com o simulador configurado, o ponto de partida é:

```sh
dotnet workload install ios
dotnet run --project hosts/LucidTensor.UI.iOS/LucidTensor.UI.iOS.csproj -c Debug
```

Executar em um iPhone físico exige também o provisionamento e a assinatura configurados no Xcode. Consulte a [documentação de execução no iOS](https://docs.avaloniaui.net/docs/deployment/ios). As releases deste projeto não incluem um pacote iOS.

## Publicar novas versões

### GitHub Pages

O workflow **Publicar versão web**, em `.github/workflows/pages.yml`, utiliza o SDK .NET `10.0.116` e a carga de trabalho `10.0.102`. Ele compila os arquivos estáticos e publica o conteúdo de `wwwroot`.

1. No repositório, abra **Settings → Pages** e escolha **GitHub Actions** como origem.
2. Com as alterações disponíveis na `main`, abra **Actions → Publicar versão web → Run workflow** e selecione a branch `main`.
3. Aguarde a conclusão e abra o endereço informado na etapa de publicação.

A publicação é manual e aceita a `main` como origem. O site do projeto usa o caminho `/LucidTensor/`. Veja os [requisitos do GitHub Pages com Actions](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

### APK assinado

Para gerar um APK de distribuição, utilize uma chave de assinatura do projeto guardada fora do repositório. O exemplo abaixo usa Bash, uma chave com alias `lucidtensor` e uma senha lida sem exibi-la no terminal:

```sh
read -r -s -p "Senha da chave: " LUCIDTENSOR_SIGNING_PASSWORD
export LUCIDTENSOR_SIGNING_PASSWORD
dotnet publish hosts/LucidTensor.UI.Android/LucidTensor.UI.Android.csproj \
  -c Release -r android-arm64 -o artifacts/android \
  -p:AndroidKeyStore=true \
  -p:AndroidSigningKeyStore="CAMINHO_DA_CHAVE/lucidtensor.keystore" \
  -p:AndroidSigningKeyAlias=lucidtensor \
  -p:AndroidSigningStorePass=env:LUCIDTENSOR_SIGNING_PASSWORD \
  -p:AndroidSigningKeyPass=env:LUCIDTENSOR_SIGNING_PASSWORD
unset LUCIDTENSOR_SIGNING_PASSWORD
```

Substitua o caminho da chave. O arquivo que termina em `-Signed.apk`, na pasta `artifacts/android`, é o pacote de distribuição. Ao criar a release no GitHub, anexe-o com o nome `LucidTensor-android-arm64.apk` para manter o link de download deste README.

As atualizações do aplicativo devem usar a mesma chave e incrementar `ApplicationVersion` no projeto Android. Guarde uma cópia da chave e da senha. Consulte as [orientações de assinatura do .NET para Android](https://learn.microsoft.com/dotnet/android/building-apps/build-process#signing-the-package).
