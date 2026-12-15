package tenetone.recorder;

import javax.swing.JButton;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.SwingUtilities;

import java.awt.BorderLayout;
import java.awt.FlowLayout;
import java.awt.event.ActionEvent;
import java.awt.event.ActionListener;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;

final class RecorderWindow {
    private static JFrame frame;
    private static JLabel status;
    private static JLabel path;
    private static JLabel packets;
    private static JButton toggle;

    private RecorderWindow() {
    }

    static void show() {
        if (!UiConfig.enabled) {
            return;
        }
        SwingUtilities.invokeLater(new Runnable() {
            public void run() {
                frame = new JFrame("TenetOne recorder");
                frame.setAlwaysOnTop(true);
                frame.setLayout(new BorderLayout(8, 8));
                status = new JLabel(" ");
                path = new JLabel(" ");
                packets = new JLabel(" ");
                JPanel center = new JPanel(new BorderLayout(4, 4));
                center.add(status, BorderLayout.NORTH);
                center.add(path, BorderLayout.CENTER);
                center.add(packets, BorderLayout.SOUTH);
                frame.add(center, BorderLayout.CENTER);
                JPanel buttons = new JPanel(new FlowLayout(FlowLayout.RIGHT));
                toggle = new JButton("pause");
                toggle.addActionListener(new ActionListener() {
                    public void actionPerformed(ActionEvent e) {
                        RecorderState.setRecording(!RecorderState.isRecording());
                        update();
                    }
                });
                JButton mark = new JButton("mark");
                mark.addActionListener(new ActionListener() {
                    public void actionPerformed(ActionEvent e) {
                        RecorderState.mark("manual_mark");
                    }
                });
                buttons.add(mark);
                buttons.add(toggle);
                frame.add(buttons, BorderLayout.SOUTH);
                frame.setDefaultCloseOperation(JFrame.DO_NOTHING_ON_CLOSE);
                frame.addWindowListener(new WindowAdapter() {
                    public void windowClosing(WindowEvent e) {
                        frame.setVisible(false);
                    }
                });
                frame.setSize(520, 130);
                frame.setLocationByPlatform(true);
                frame.setVisible(true);
                update();
            }
        });
    }

    static void update() {
        if (frame == null) {
            return;
        }
        SwingUtilities.invokeLater(new Runnable() {
            public void run() {
                status.setText(RecorderState.status());
                path.setText(RecorderState.path());
                packets.setText(RecorderState.packets() + " packets");
                toggle.setText(RecorderState.isRecording() ? "pause" : "record");
            }
        });
    }
}
