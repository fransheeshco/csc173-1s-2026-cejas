
# Lecture 03 Activity: Notes

Name: Cejas, Francis Nelson M. Student ID: 2023-1209

## My photos (Parts 0 to 6)

How many photos, and what each shows (one line each):

Number of photos: 4

1. Baby powder – A photo of a baby powder container.
2. Bottle – A photo of a coca cola bottle.
3. Playing Card – A photo of playing cards container.
4. Window – A photo of a window.

## My dataset (Part 7)

[Download the Mouse and Deodorant photo dataset from Google Drive](https://drive.google.com/drive/folders/1u1RCA3nA_p2obbqQT-jlNzMCunnFE_46?usp=sharing).

Categories: Computer Mouse vs. Deodorant
Photos per category: 20 and 20
How I took them (places, backgrounds, lighting, angles): a table, from the top, sides, darkened photos, lying down, and on the side.
Final validation accuracy: transfer `1.00`· from scratch`0.30`

## My kernel (Part 2c)

The numbers, and what it detects: 

[[-1, -1,  2],

 [-1,  2, -1],

 [ 2, -1, -1]]

My kernel detects diagonal edges, particularly those going from the bottom-left to the top-right. The positive values (2) emphasize pixels along that diagonal, while the negative values (-1) compare them with surrounding pixels. This helps highlight diagonal patterns and changes in brightness. In my window photo, it detects some diagonal details and reflections, although most of the visible edges are vertical or horizontal.

## AI and outside help

List any AI tools, websites or classmates you used, and for what. Write "None" if none.
I used Codex to help me with the coding portion of the python notebook and help me understand the concepts i still struggled to understand.
