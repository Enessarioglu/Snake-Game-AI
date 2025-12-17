using System;
using System.Drawing;
using System.Windows.Forms;
using System.Windows.Forms.DataVisualization.Charting;

namespace AI_Snake
{
    public partial class Form2 : Form
    {

        public Form2()
        {
            InitializeComponent();
        }

        private void Form2_Load(object sender, EventArgs e)
        {

        }

    }


    public class GraphForm : Form
    {
        private readonly Chart chart = new Chart();
        private const int MaxPoints = 20;

        private readonly Series seriesValue;
        private readonly Series seriesAvg;

        private int count = 0;
        private double sum = 0;

        public GraphForm()
        {
            Text = "Scores Graph";
            //WindowState = FormWindowState.Maximized;

            chart.Dock = DockStyle.Fill;

            var area = new ChartArea("main");
            area.AxisX.Title = "Game #";
            area.AxisY.Title = "Score";
            area.AxisX.MajorGrid.Enabled = false;
            area.AxisY.MajorGrid.LineDashStyle = ChartDashStyle.Dash;
            chart.ChartAreas.Add(area);

            seriesValue = new Series("Score")
            {
                ChartType = SeriesChartType.Line,
                Color = Color.LimeGreen,
                BorderWidth = 3,
                ChartArea = "main"
            };

            seriesAvg = new Series("Average")
            {
                ChartType = SeriesChartType.Line,
                Color = Color.Gold,
                BorderWidth = 3,
                ChartArea = "main"
            };

            chart.Series.Add(seriesValue);
            chart.Series.Add(seriesAvg);

            Controls.Add(chart);
        }

        public void UpdateGraph(int score)
        {
            count++;
            sum += score;
            double avg = sum / count;  

            seriesValue.Points.AddXY(count, score);
            seriesAvg.Points.AddXY(count, avg);

            if (seriesValue.Points.Count > MaxPoints)
            {
                seriesValue.Points.RemoveAt(0);
                seriesAvg.Points.RemoveAt(0);
            }

            chart.ChartAreas["main"].RecalculateAxesScale();
        }

    }

}
