
using AI_Snake;
using System.Runtime.InteropServices;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
namespace AI_Snake
{
    public partial class Form1 : Form
    {
        public Form1()
        {
            InitializeComponent();

        }
        protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
        {
            if (keyData == Keys.Escape)
            {
                moreTrain = !moreTrain;
            }


            return true;
        }
        SnakeGame game = new SnakeGame(20, 20);
        Screen screen;
        DqnAgent agent = new DqnAgent();
        private void Form1_Load(object sender, EventArgs e)
        {
            int cellSize = 30;
            screen = new Screen(panel1, cellSize, game);
            this.FormBorderStyle = FormBorderStyle.None;
            this.Width = panel1.Width;
            this.Height = panel1.Height;
            timer1.Start();

        }
        private void timer1_Tick(object sender, EventArgs e)
        {
            train();
            panel1.Invalidate();

            if (moreTrain) for (int i = 0; i < 1000; i++)
            {
                train();
                //panel1.Invalidate();
            }
        }
        private GraphForm graphForm;
        public bool moreTrain = false;
        private void ShowGraphPageOnce()
        {
            if (graphForm == null || graphForm.IsDisposed)
                graphForm = new GraphForm();

            graphForm.Show();       // ayný form tekrar kullanýlýr
            graphForm.BringToFront();
        }

        // örnek: oyun bittiðinde
        private void OnSnakeDead(int score)
        {
            ShowGraphPageOnce();

            if (graphForm.InvokeRequired)
                graphForm.Invoke(new Action(() => graphForm.UpdateGraph(score)));
            else
                graphForm.UpdateGraph(score);
        }

        private void train()
        {

            float[] state = game.getState();//state of current game
            int action = agent.SelectAction(state);
            //MessageBox.Show(action.ToString());
            float reward = game.step(action);

            float[] nextState = game.getState();
            agent.Remember(state, action, reward, nextState, game.IsDead);

            var loss = agent.TrainOneStep();
            //MessageBox.Show("hoho");
            //panel1.Invalidate();
            if (game.IsDead)
            {

                OnSnakeDead(game.bodyCnt);
                game.restart();
                // show stats page

            }

        }

        private void panel1_Paint(object sender, PaintEventArgs e)
        {
            screen.drawAll(e);
        }


        private void checkBox1_CheckedChanged(object sender, EventArgs e)
        {
            moreTrain = !moreTrain;
        }
    }

}

public sealed class DqnNet : Module<Tensor, Tensor>
{
    private readonly Module<Tensor, Tensor> fc1;
    private readonly Module<Tensor, Tensor> fc2;
    private readonly Module<Tensor, Tensor> fc3;

    public DqnNet(int stateSize = 11, int actionSize = 3) : base("dqn")
    {
        fc1 = Linear(stateSize, 128);
        fc2 = Linear(128, 128);
        fc3 = Linear(128, actionSize);
        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        x = torch.nn.functional.relu(fc1.forward(x));
        x = torch.nn.functional.relu(fc2.forward(x));
        x = fc3.forward(x); // Q-values
        return x;
    }
}
public sealed class ReplayMemory
{
    public readonly record struct Transition(float[] S, int A, float R, float[] S2, bool Done);

    private readonly Transition[] buffer;
    private int idx = 0;
    private int count = 0;
    private readonly Random rng = new();

    public int Count => count;

    public ReplayMemory(int capacity)
    {
        buffer = new Transition[capacity];
    }

    public void Push(float[] s, int a, float r, float[] s2, bool done)
    {
        buffer[idx] = new Transition((float[])s.Clone(), a, r, (float[])s2.Clone(), done);
        idx = (idx + 1) % buffer.Length;
        if (count < buffer.Length) count++;
    }

    public Transition[] Sample(int batchSize)
    {
        if (batchSize > count) throw new InvalidOperationException("Not enough samples.");
        var batch = new Transition[batchSize];
        for (int i = 0; i < batchSize; i++)
        {
            int j = rng.Next(0, count);
            batch[i] = buffer[j];
        }
        return batch;
    }
}
public sealed class DqnAgent
{
    private readonly int stateSize;
    private readonly int actionSize;

    private readonly DqnNet policy;
    private readonly DqnNet target;
    private readonly torch.optim.Optimizer optim;
    private readonly ReplayMemory memory;

    private readonly Random rng = new();

    public float Gamma { get; set; } = 0.99f;

    public float Epsilon { get; set; } = 1.0f;      // exploration prob
    public float EpsilonMin { get; set; } = 0.05f;
    public float EpsilonDecay { get; set; } = 0.995f;

    public int BatchSize { get; set; } = 64;
    public int TrainStart { get; set; } = 500;      // wait until memory fills a bit

    private int steps = 0;
    public int TargetUpdateEvery { get; set; } = 500;

    public DqnAgent(int stateSize = 11, int actionSize = 3, int replayCapacity = 50_000, float lr = 1e-3f)
    {
        this.stateSize = stateSize;
        this.actionSize = actionSize;

        policy = new DqnNet(stateSize, actionSize);
        target = new DqnNet(stateSize, actionSize);

        // copy policy -> target initially
        target.load_state_dict(policy.state_dict());

        optim = torch.optim.Adam(policy.parameters(), lr);
        memory = new ReplayMemory(replayCapacity);
    }

    // 0=Left, 1=Forward, 2=Right
    public int SelectAction(float[] state11)
    {
        // explore
        if (rng.NextDouble() < Epsilon) return rng.Next(0, actionSize);

        using var s = tensor(state11, dtype: ScalarType.Float32).unsqueeze(0); // [1,11]
        using var q = policy.forward(s);                                       // [1,3]
        return q.argmax(1).ToInt32();
    }

    public void Remember(float[] s, int a, float r, float[] s2, bool done)
        => memory.Push(s, a, r, s2, done);

    public float? TrainOneStep()
    {
        steps++;

        // decay epsilon over time (after each step)
        if (Epsilon > EpsilonMin) Epsilon *= EpsilonDecay;

        if (memory.Count < TrainStart) return null;
        if (memory.Count < BatchSize) return null;

        var batch = memory.Sample(BatchSize);

        // Build tensors [B,11], [B], [B], [B,11], [B]
        var states = new float[BatchSize * stateSize];
        var nextStates = new float[BatchSize * stateSize];
        var actions = new long[BatchSize];
        var rewards = new float[BatchSize];
        var dones = new float[BatchSize];

        for (int i = 0; i < BatchSize; i++)
        {
            var t = batch[i];
            Array.Copy(t.S, 0, states, i * stateSize, stateSize);
            Array.Copy(t.S2, 0, nextStates, i * stateSize, stateSize);
            actions[i] = t.A;
            rewards[i] = t.R;
            dones[i] = t.Done ? 1f : 0f;
        }

        using var S = tensor(states, dtype: ScalarType.Float32).reshape(BatchSize, stateSize);
        using var S2 = tensor(nextStates, dtype: ScalarType.Float32).reshape(BatchSize, stateSize);
        using var A = tensor(actions, dtype: ScalarType.Int64);
        using var R = tensor(rewards, dtype: ScalarType.Float32);
        using var D = tensor(dones, dtype: ScalarType.Float32);

        // Q(s,a)
        using var qAll = policy.forward(S);                    // [B,3]
        using var qChosen = qAll.gather(1, A.unsqueeze(1))      // [B,1]
                               .squeeze(1);                    // [B]

        // target: r + gamma * max_a' Q_target(s',a') * (1-done)
        using var nextQ = target.forward(S2);                  // [B,3]
        using var nextMax = nextQ.max(1).values;               // [B]
        using var targetQ = R + (Gamma * nextMax * (1 - D));   // [B]

        using var loss = torch.nn.functional.mse_loss(qChosen, targetQ.detach());

        optim.zero_grad();
        loss.backward();
        optim.step();

        // update target network occasionally
        if (steps % TargetUpdateEvery == 0)
            target.load_state_dict(policy.state_dict());

        return loss.ToSingle();
    }
}
class SnakeGame
{
    private const float StepPenalty = -0.01f;
    private const float CloserReward = 0.05f;
    private const float FartherPenalty = -0.05f;
    public bool IsDead { get; private set; }
    public int w { get; set; }
    public int h { get; set; }
    int[] cells;
    //1 == body
    //2 == apple
    public Queue<int> body { get; set; }
    public int headPos { get; set; }
    public int applePos { get; set; }
    int max;
    public int bodyCnt { get; set; }
    //directions
    //0 right 1 down 2 left 3 up
    int[] directions;
    public int direction { get; set; }
    int[] dirs;
    public SnakeGame(int WCellCnt, int HCellCnt)
    {
        w = WCellCnt; h = HCellCnt;
        max = w * h;
        directions = new int[] { 1, w, -1, -w };
        dirs = new int[] { -w, 1, w, -1, -w, 1 };
        restart();
    }
    public float[] getState()
    {
        float[] res = new float[11];
        int j = 0;
        //for (int i = -1; i < 2; i++) res[i + 1] = getDanger(headPos + directions[(this.direction)]);
        int left = (direction + 3) % 4;
        int front = direction;
        int right = (direction + 1) % 4;
        res[0] = getDanger(left);
        res[1] = getDanger(front);
        res[2] = getDanger(right);
        res[direction + 3] = 1;
        res[7] = isAppleCloser(left);
        res[8] = isAppleCloser(front);
        res[9] = isAppleCloser(right);
        res[10] = isAppleCloser((front + 2) % 4);


        //MessageBox.Show(res[7].ToString() + res[8].ToString() + res[9].ToString() + res[10].ToString());
        return res;
    }
    Random random = new Random();
    public void restart()
    {
        IsDead = false;
        direction = random.Next(0, 4);
        body = new Queue<int>();
        cells = new int[max];
        headPos = random.Next(0, max);
        cells[headPos] = 1;
        makeApple();
        body.Enqueue(headPos);
        bodyCnt = 1;
        //Console.WriteLine("Restarted");

    }
    public float step(int action)
    {

        // action: 0=left, 1=straight, 2=right
        int turn = action - 1;
        direction = (direction + turn + 4) % 4;

        // distance before move 
        int hx = headPos % w, hy = headPos / w;
        int ax = applePos % w, ay = applePos / w;
        int distBefore = Math.Abs(hx - ax) + Math.Abs(hy - ay);

        int newPos = NextPos(direction, out bool hitWall);

        if (hitWall || cells[newPos] == 1)
        {
            IsDead = true;
            return -20f;
        }

        float reward = 0f;

        if (newPos == applePos)
        {
            cells[applePos] = 0;
            reward = 10f;
            bodyCnt++;
            if (bodyCnt == max) IsDead = true;
            makeApple();
        }
        else
        {
            cells[body.Dequeue()] = 0;

            int nx = newPos % w, ny = newPos / w;
            int distAfter = Math.Abs(nx - ax) + Math.Abs(ny - ay);

            reward += StepPenalty;

            if (distAfter < distBefore) reward += CloserReward;
            else if (distAfter > distBefore) reward += FartherPenalty;
        }

        headPos = newPos;
        cells[headPos] = 1;
        body.Enqueue(headPos);

        return reward;
    }

    private int NextPos(int dir, out bool hitWall)
    {
        int x = headPos % w;
        int y = headPos / w;

        hitWall = false;

        // 0:right, 1:down, 2:left, 3:up
        if (dir == 0 && x == w - 1) { hitWall = true; return headPos; }
        if (dir == 2 && x == 0) { hitWall = true; return headPos; }
        if (dir == 3 && y == 0) { hitWall = true; return headPos; }
        if (dir == 1 && y == h - 1) { hitWall = true; return headPos; }

        return headPos + directions[dir];
    }

    private void makeApple()
    {
        applePos = random.Next(0, max);
        while (cells[applePos] == 1) applePos = random.Next(0, max);
        cells[applePos] = 2;
    }
    //public void printTable()
    //{
    //    int j = 0;
    //    for (int i = 0; i < max; i++)
    //    {
    //        Console.Write(cells[i] + "  ");
    //        j++;
    //        if (j >= w)
    //        {
    //            Console.WriteLine();
    //            j = 0;
    //        }
    //    }
    //    Console.WriteLine("Body Count = " + bodyCnt);
    //}

    private float isAppleCloser(int dir)
    {
        int newPos = NextPos(dir, out bool hitWall);
        if (hitWall) return 0f; // duvara çarpacaksa "closer" sayma

        int x = headPos % w, y = headPos / w;
        int nx = newPos % w, ny = newPos / w;

        int ax = applePos % w, ay = applePos / w;

        int d0 = Math.Abs(x - ax) + Math.Abs(y - ay);
        int d1 = Math.Abs(nx - ax) + Math.Abs(ny - ay);

        return (d1 < d0) ? 1f : 0f;
    }

    private float getDanger(int dir)
    {
        int newPos = NextPos(dir, out bool hitWall);
        if (hitWall) return 1f;
        if (cells[newPos] == 1) return 1f;
        return 0f;
    }

}
    class Screen
    {
        public Color appleColor = Color.Red;
        public Color tailColor = Color.Blue;
        public Color headColor = Color.Black;
        Brush appleBrush;
        Brush tailBrush;
        Brush headBrush;
        //0 apple 1 tail 2 head
        public void newBrushApple(Color color)
        {
            appleBrush = new SolidBrush(color);
        }
        public void newBrushTail(Color color)
        {
            tailBrush = new SolidBrush(color);
        }
        public void newBrushHead(Color color)
        {
            headBrush = new SolidBrush(color);
        }
        private void drawBorder(PaintEventArgs e)
        {
            //MessageBox.Show("ScWidth: " + Scwidth + " Scheight: " + Scheight);
            using (Pen pen = new Pen(Color.Gold))
            {
                e.Graphics.DrawLine(pen, 0, 0, Scwidth, 0); //up line
                e.Graphics.DrawLine(pen, 0, 0, 0, Scheight); //left line
                e.Graphics.DrawLine(pen, Scwidth, 0, Scwidth, Scheight); //right line
                e.Graphics.DrawLine(pen, Scwidth, Scheight, 0, Scheight); //bottom line
            }
        }
        private void drawSquare(PaintEventArgs e, Brush brush, int x, int y, int margin = 2)
        {

            //MessageBox.Show(x.ToString() + " " + y.ToString() + " " + cellsize.ToString());
            e.Graphics.FillRectangle(brush, x * CellSize + margin, y * CellSize + margin, CellSize - margin * 2, CellSize - margin * 2);
        }
        private void drawTails(PaintEventArgs e)
        {

            int prevx = -2;
            int prevy = -2;
            foreach (var pos in game.body)
            {
                int x = pos % WCnt;
                int y = pos / WCnt;
                int xStart = x * CellSize + TailMargin;
                int yStart = y * CellSize + TailMargin;
                int height = CellSize;
                int width = CellSize;
                if (x + 1 == prevx)
                {
                    width += width;
                } //previous one was right
                else if (x - 1 == prevx)
                {
                    xStart = prevx * CellSize + TailMargin;
                    width += width;
                } //previous one was left
                else if (y + 1 == prevy)
                {
                    height += height;
                } //previous one was below
                else if (y - 1 == prevy)
                {
                    yStart = prevy * CellSize + TailMargin;
                    height += height;
                    //MessageBox.Show("3");
                } //previous one was up
                  //MessageBox.Show(x.ToString() + " " + y.ToString() + " " + cellSize.ToString());
                e.Graphics.FillRectangle(tailBrush, xStart, yStart, width - TailMargin * 2, height - TailMargin * 2);
                prevx = x;
                prevy = y;
            }

        }

        public void drawAll(PaintEventArgs e)
        {
            drawSquare(e, appleBrush, game.applePos % WCnt, game.applePos / WCnt, AppleMargin);
            drawTails(e);
            drawSquare(e, headBrush, game.headPos % WCnt, game.headPos / WCnt, HeadMargin);

            //drawBorder(e);
        }
        public int Scwidth { get; set; }
        public int Scheight { get; set; }
        public int HeadMargin { get; set; }
        public int TailMargin { get; set; }
        public int AppleMargin { get; set; }
        public int CellSize { get; set; }
        public int WCnt { get; set; }
        public SnakeGame game { get; }
        public Screen(Panel panel, int cell_size, SnakeGame Sgame, int headMargin = 2, int tailMargin = 4, int appleMargin = 2)
        {
            game = Sgame;
            WCnt = Sgame.w;
            CellSize = cell_size;
            panel.Width = Scwidth = WCnt * cell_size;
            panel.Height = Scheight = game.h * cell_size;
            HeadMargin = headMargin;
            TailMargin = tailMargin;
            AppleMargin = appleMargin;
            newBrushApple(appleColor);
            newBrushTail(tailColor);
            newBrushHead(headColor);
            typeof(Panel).InvokeMember("DoubleBuffered",
    System.Reflection.BindingFlags.SetProperty |
    System.Reflection.BindingFlags.Instance |
    System.Reflection.BindingFlags.NonPublic,
    null, panel, new object[] { true });////removes flashing


        }
    }

